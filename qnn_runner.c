// qnn_runner.c —— 自写 QNN 加载器 v10（bionic, aarch64, QNN 2.40 头文件）
// v10：bin 模式新增 QNR_IN_DIR / QNR_OUT_DIR —— 每个输入张量从 <in_dir>/<名字>.raw 读 fp32（文件名 = 张量名中非字母数字下划线替换为 _），
//       每个输出张量写成 fp32 raw 到 <out_dir>/<名字>.raw（用于多输入段与 NPU 链式推理）；未设置时行为同 v9c（单文件）。
// v9c（bin 模式，按设备 System 头文件取证结果硬编码）：
//   dlopen libQnnSystem → QnnSystemInterface_getProviders(&sps,&n) → systemContextCreate(&sysCtx)
//   → systemContextGetBinaryInfo(sysCtx, buf, size, &binfo, &biSize)
//   → 按 binfo->version（V1/V2/V3）取 numGraphs/graphs（QnnSystemContext_GraphInfo_t*）
//   → 按 graphs[g].version 取 graphInfoV1/V2 的 graphName/numGraphInputs/graphInputs/numGraphOutputs/graphOutputs
//     （注意：2.40 的 GraphInfo 里直接是 Qnn_Tensor_t*，无 TensorMap；张量自带 binary 里的真实 ID）
//   → 直接在这些张量上填 clientBuf（输入 fp32→fp16，输出分配）→ contextCreateFromBinary → graphRetrieve → execute
// 其余同 v8：perf 投票（QNR_PERF=burst|rpc|none）、无缓冲 stdout、阶段标记、错误 _exit、lib 模式 compose。
// 用法:
//   qnn_runner lib <lib.so>  <in.raw> <out.raw> [save_ctx.bin]
//   qnn_runner bin <ctx.bin> <in.raw> <out.raw> <graphName>
//   QNR_LOG=verbose|info|warn|error（默认 warn）
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <time.h>
#include <ctype.h>
#include <unistd.h>
#include <dlfcn.h>
#include "QNN/QnnLog.h"
#include "QNN/QnnTypes.h"
#include "QNN/QnnError.h"
#include "QNN/QnnBackend.h"
#include "QNN/QnnDevice.h"
#include "QNN/QnnContext.h"
#include "QNN/QnnGraph.h"
#include "QNN/QnnTensor.h"
#include "QNN/QnnInterface.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpPerfInfrastructure.h"
#include "QNN/System/QnnSystemInterface.h"
#include "QNN/System/QnnSystemContext.h"

typedef struct { const char* graphName; const QnnGraph_Config_t** graphConfigs; } CfgNameFirst_t;
typedef struct { const QnnGraph_Config_t** graphConfigs; const char* graphName; } CfgConfigsFirst_t;
typedef struct {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
} GraphInfo_t;
typedef GraphInfo_t* GraphInfoPtr_t;
typedef Qnn_ErrorHandle_t (*GetProvidersFn_t)(const QnnInterface_t*** providerList, uint32_t* numProviders);
typedef Qnn_ErrorHandle_t (*GetSysProvidersFn_t)(const QnnSystemInterface_t*** providerList, uint32_t* numProviders);
typedef int (*ComposeFn_t)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
                           const void*, uint32_t, GraphInfoPtr_t**, uint32_t*,
                           bool, QnnLog_Callback_t, QnnLog_Level_t);

enum {
  ST_INIT, ST_DLOPEN_HTP, ST_GETPROV, ST_LOGCREATE, ST_BACKENDCREATE, ST_DEVICECREATE,
  ST_PERF, ST_DLOPEN_MODEL, ST_CONTEXTCREATE, ST_COMPOSE_NULL, ST_COMPOSE_NAMEFIRST, ST_COMPOSE_CONFIGSFIRST,
  ST_GRAPHINFO, ST_FILLINPUT, ST_ALLOCOUTPUT, ST_FINALIZE, ST_EXECUTE, ST_DUMP,
  ST_GETBINSIZE, ST_GETBIN, ST_SAVECTX,
  ST_BIN_READ, ST_SYS_CREATE, ST_SYS_GETINFO, ST_BIN_TENSORS, ST_BIN_CREATE, ST_BIN_RETRIEVE, ST_BIN_EXECUTE, ST_BIN_DUMP, ST_MAX
};
static const char* kStages[ST_MAX] = {
  "init", "dlopen libQnnHtp", "getProviders", "logCreate", "backendCreate", "deviceCreate",
  "perf vote", "dlopen model", "contextCreate", "compose(null cfg)", "compose(name-first cfg)", "compose(configs-first cfg)",
  "graphInfo", "fill input", "alloc output", "graphFinalize", "graphExecute", "dump output",
  "contextGetBinarySize", "contextGetBinary", "save ctx",
  "bin read", "sys create", "sys getBinaryInfo", "bin tensors", "bin createFromBinary", "bin graphRetrieve", "bin graphExecute", "bin dump"
};
static volatile sig_atomic_t g_stage = ST_INIT;
static void onFatal(int sig) {
  fprintf(stderr, "[SIG] signal %d during stage %d: %s\n", sig, (int)g_stage, kStages[g_stage]);
  signal(sig, SIG_DFL);
  raise(sig);
}
#define STAGE(id) do { g_stage = (id); fprintf(stderr, "[stage] %s\n", kStages[id]); } while (0)
static void die(int rc) {
  fflush(stdout);
  fprintf(stderr, "[exit] rc=%d\n", rc);
  _exit(rc);
}
static double now_ms(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static void logcb(const char* fmt, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
  (void)level; (void)timestamp;
  vfprintf(stdout, fmt, args);
  fputc('\n', stdout);
  fflush(stdout);
}
static void* aalloc(size_t n) {
  void* p = NULL;
  size_t sz = ((n + 4095) / 4096) * 4096;
  if (posix_memalign(&p, 4096, sz) != 0) return NULL;
  return p;
}
static uint16_t f32_to_f16(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint16_t sign = (uint16_t)((x >> 16) & 0x8000);
  int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t man = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00);
  uint32_t m10 = man >> 13, rem = man & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (m10 & 1))) {
    m10 += 1;
    if (m10 == 0x400) { m10 = 0; exp += 1; if (exp >= 31) return (uint16_t)(sign | 0x7c00); }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | m10);
}
static float f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000)) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, x;
  if (exp == 0) {
    if (!man) { float f; uint32_t z = sign; memcpy(&f, &z, 4); return f; }
    int e = -1; do { e++; man <<= 1; } while (!(man & 0x400));
    man &= 0x3ff; x = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
  } else if (exp == 31) x = sign | 0x7f800000 | (man << 13);
  else x = sign | ((uint32_t)(exp - 15 + 127) << 23) | (man << 13);
  float f; memcpy(&f, &x, 4); return f;
}
static size_t itemsize(Qnn_DataType_t dt) {
  switch (dt) {
    case QNN_DATATYPE_FLOAT_16: case QNN_DATATYPE_UFIXED_POINT_16: case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_INT_16: case QNN_DATATYPE_UINT_16: return 2;
    case QNN_DATATYPE_FLOAT_32: case QNN_DATATYPE_UFIXED_POINT_32: case QNN_DATATYPE_SFIXED_POINT_32:
    case QNN_DATATYPE_INT_32: case QNN_DATATYPE_UINT_32: return 4;
    case QNN_DATATYPE_UFIXED_POINT_8: case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_INT_8: case QNN_DATATYPE_UINT_8: case QNN_DATATYPE_BOOL_8: return 1;
    default: return 2;
  }
}
static size_t tensor_elems(const Qnn_Tensor_t* t) {
  size_t n = 1;
  for (uint32_t i = 0; i < t->v2.rank; i++) n *= (size_t)t->v2.dimensions[i];
  return n;
}
static int report(QNN_INTERFACE_VER_TYPE* I, const char* step, Qnn_ErrorHandle_t err) {
  if (err == QNN_SUCCESS) return 0;
  const char* msg = NULL;
  if (I && I->errorGetMessage) I->errorGetMessage(err, &msg);
  fprintf(stderr, "[ERR] %s: code=0x%08x msg=%s\n", step, (unsigned)err, msg ? msg : "(null)");
  if (msg && I && I->errorFreeVerboseMessage) I->errorFreeVerboseMessage(msg);
  return 1;
}
static void print_dims(const Qnn_Tensor_t* t) {
  printf("rank=%u dims[0..2]=%u,%u,%u", t->v2.rank,
         t->v2.rank > 0 ? t->v2.dimensions[0] : 0u, t->v2.rank > 1 ? t->v2.dimensions[1] : 0u,
         t->v2.rank > 2 ? t->v2.dimensions[2] : 0u);
}
static int check_v2(const Qnn_Tensor_t* t, const char* tag) {
  if (t->version != QNN_TENSOR_VERSION_2) {
    fprintf(stderr, "[ERR] %s tensor %s version=%d (expect V2)\n", tag, t->v2.name, (int)t->version);
    return 1;
  }
  return 0;
}
static int fill_input_fp16(Qnn_Tensor_t* t, const char* path) {
  if (check_v2(t, "input")) return 1;
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  printf("[in ] %s id=%u ver=%d type=%d dtype=%d memType=%d ", t->v2.name, t->v2.id, (int)t->version,
         (int)t->v2.type, (int)t->v2.dataType, (int)t->v2.memType);
  print_dims(t);
  printf(" elems=%zu\n", el);
  if (isz != 2 || t->v2.dataType != QNN_DATATYPE_FLOAT_16) {
    fprintf(stderr, "[ERR] input %s dataType not fp16 (%d)\n", t->v2.name, (int)t->v2.dataType);
    return 1;
  }
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); return 1; }
  float* src = malloc(el * 4);
  if (fread(src, 4, el, f) != el) { fprintf(stderr, "[ERR] short read %s\n", path); fclose(f); free(src); return 1; }
  fclose(f);
  uint16_t* dst = aalloc(el * 2);
  if (!dst) { fprintf(stderr, "[ERR] oom\n"); free(src); return 1; }
  for (size_t i = 0; i < el; i++) dst[i] = f32_to_f16(src[i]);
  free(src);
  t->v2.clientBuf.data = dst;
  t->v2.clientBuf.dataSize = (uint32_t)(el * 2);
  return 0;
}
static int alloc_output(Qnn_Tensor_t* t) {
  if (check_v2(t, "output")) return 1;
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  uint8_t* buf = aalloc(el * isz);
  if (!buf) { fprintf(stderr, "[ERR] oom\n"); return 1; }
  memset(buf, 0, el * isz);
  t->v2.clientBuf.data = buf;
  t->v2.clientBuf.dataSize = (uint32_t)(el * isz);
  printf("[out] %s id=%u ver=%d type=%d dtype=%d memType=%d ", t->v2.name, t->v2.id, (int)t->version,
         (int)t->v2.type, (int)t->v2.dataType, (int)t->v2.memType);
  print_dims(t);
  printf(" elems=%zu bytes=%u\n", el, t->v2.clientBuf.dataSize);
  return 0;
}
static void dump_output(const Qnn_Tensor_t* t, const char* path) {
  FILE* f = fopen(path, "wb");
  if (!f) { perror(path); return; }
  fwrite(t->v2.clientBuf.data, 1, t->v2.clientBuf.dataSize, f);
  fclose(f);
  printf("[dump] %s (%u bytes)\n", path, t->v2.clientBuf.dataSize);
  if (t->v2.dataType == QNN_DATATYPE_FLOAT_16) {
    const uint16_t* h = (const uint16_t*)t->v2.clientBuf.data;
    printf("[out sample]");
    for (int i = 0; i < 5 && (size_t)i < tensor_elems(t); i++) printf(" %.5f", f16_to_f32(h[i]));
    printf("\n");
  }
}
static const char* sanitize_name(const char* s) {   // static buffer（最近一次调用有效）
  static char buf[256];
  size_t j = 0;
  for (size_t i = 0; s && s[i] && j + 1 < sizeof(buf); i++)
    buf[j++] = (isalnum((unsigned char)s[i]) || s[i] == '_') ? s[i] : '_';
  buf[j] = 0;
  return buf;
}
static void dump_output_fp32(const Qnn_Tensor_t* t, const char* path) {   // bin 模式（QNR_OUT_DIR）：fp16 → fp32 raw
  size_t el = tensor_elems(t);
  FILE* f = fopen(path, "wb");
  if (!f) { perror(path); return; }
  if (t->v2.dataType == QNN_DATATYPE_FLOAT_16) {
    const uint16_t* h = (const uint16_t*)t->v2.clientBuf.data;
    float* dst = malloc(el * 4);
    if (!dst) { fclose(f); fprintf(stderr, "[ERR] oom\n"); return; }
    for (size_t i = 0; i < el; i++) dst[i] = f16_to_f32(h[i]);
    fwrite(dst, 4, el, f);
    free(dst);
  } else {
    fwrite(t->v2.clientBuf.data, 1, t->v2.clientBuf.dataSize, f);
  }
  fclose(f);
  printf("[dump] %s (fp32, %zu elems)\n", path, el);
}
static int perf_apply(QnnHtpDevice_PerfInfrastructure_t* pi, uint32_t cfgId,
                      const QnnHtpPerfInfrastructure_PowerConfig_t** cfgs, const char* tag) {
  Qnn_ErrorHandle_t se = pi->setPowerConfig(cfgId, cfgs);
  printf("[perf] setPowerConfig(%s) rc=0x%08x\n", tag, (unsigned)se);
  return se == QNN_SUCCESS;
}
static void perf_vote(QNN_INTERFACE_VER_TYPE* I) {
  STAGE(ST_PERF);
  const char* mode = getenv("QNR_PERF");
  if (mode && !strcmp(mode, "none")) { printf("[perf] skipped (QNR_PERF=none)\n"); return; }
  if (!I->deviceGetInfrastructure) { printf("[perf] deviceGetInfrastructure fn null\n"); return; }
  QnnDevice_Infrastructure_t infra = NULL;
  Qnn_ErrorHandle_t gi = I->deviceGetInfrastructure(&infra);
  printf("[perf] getInfrastructure rc=0x%08x infra=%p\n", (unsigned)gi, (void*)infra);
  if (gi != QNN_SUCCESS || !infra) return;
  QnnHtpDevice_PerfInfrastructure_t* pi = (QnnHtpDevice_PerfInfrastructure_t*)infra;
  if (!pi->createPowerConfigId || !pi->setPowerConfig) {
    printf("[perf] perf infra fn null (create=%p set=%p)\n",
           (void*)pi->createPowerConfigId, (void*)pi->setPowerConfig);
    return;
  }
  uint32_t cfgId = 0;
  Qnn_ErrorHandle_t ce = pi->createPowerConfigId(0u, 0u, &cfgId);
  printf("[perf] createPowerConfigId rc=0x%08x id=%u\n", (unsigned)ce, cfgId);
  if (ce != QNN_SUCCESS) return;
  QnnHtpPerfInfrastructure_PowerConfig_t dcvsCfg, rpcCfg;
  memset(&dcvsCfg, 0, sizeof(dcvsCfg));
  memset(&rpcCfg, 0, sizeof(rpcCfg));
  dcvsCfg.option                      = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  dcvsCfg.dcvsV3Config.contextId      = 0u;
  dcvsCfg.dcvsV3Config.setDcvsEnable  = 1u;
  dcvsCfg.dcvsV3Config.dcvsEnable     = 0u;
  dcvsCfg.dcvsV3Config.setSleepLatency = 1u;
  dcvsCfg.dcvsV3Config.sleepLatency   = 40u;
  dcvsCfg.dcvsV3Config.setBusParams   = 1u;
  dcvsCfg.dcvsV3Config.busVoltageCornerMin    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  dcvsCfg.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  dcvsCfg.dcvsV3Config.busVoltageCornerMax    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  dcvsCfg.dcvsV3Config.setCoreParams  = 1u;
  dcvsCfg.dcvsV3Config.coreVoltageCornerMin    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  dcvsCfg.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  dcvsCfg.dcvsV3Config.coreVoltageCornerMax    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  rpcCfg.option                   = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
  rpcCfg.rpcControlLatencyConfig  = 100u;
  int done = 0;
  if (!mode || strcmp(mode, "rpc") != 0) {
    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgsA[] = {&dcvsCfg, &rpcCfg, NULL};
    done = perf_apply(pi, cfgId, cfgsA, "dcvs+rpc");
    if (!done) {
      const QnnHtpPerfInfrastructure_PowerConfig_t* cfgsC[] = {&dcvsCfg, NULL};
      done = perf_apply(pi, cfgId, cfgsC, "dcvs-only");
    }
  }
  if (!done) {
    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgsB[] = {&rpcCfg, NULL};
    perf_apply(pi, cfgId, cfgsB, "rpc-only");
  }
}
int main(int argc, char** argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  signal(SIGSEGV, onFatal); signal(SIGBUS, onFatal); signal(SIGILL, onFatal);
  signal(SIGABRT, onFatal); signal(SIGFPE, onFatal);
  if (argc < 5) {
    fprintf(stderr,
            "usage:\n  %s lib <lib.so> <in.raw> <out.raw> [save_ctx.bin]\n"
            "  %s bin <ctx.bin> <in.raw> <out.raw> <graphName>\n",
            argv[0], argv[0]);
    return 2;
  }
  const char* mode = argv[1];
  const char* target = argv[2], *inRaw = argv[3], *outRaw = argv[4];
  QnnLog_Level_t lvl = QNN_LOG_LEVEL_WARN;
  const char* le = getenv("QNR_LOG");
  if (le) {
    if (!strcmp(le, "verbose")) lvl = QNN_LOG_LEVEL_VERBOSE;
    else if (!strcmp(le, "info")) lvl = QNN_LOG_LEVEL_INFO;
    else if (!strcmp(le, "error")) lvl = QNN_LOG_LEVEL_ERROR;
  }
  double t0 = now_ms();
  STAGE(ST_DLOPEN_HTP);
  void* hb = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
  if (!hb) { fprintf(stderr, "[ERR] dlopen libQnnHtp: %s\n", dlerror()); die(1); }
  GetProvidersFn_t getProviders = (GetProvidersFn_t)dlsym(hb, "QnnInterface_getProviders");
  if (!getProviders) { fprintf(stderr, "[ERR] dlsym getProviders: %s\n", dlerror()); die(1); }
  STAGE(ST_GETPROV);
  uint32_t numProviders = 0;
  QnnInterface_t** provs = NULL;
  Qnn_ErrorHandle_t gpErr = getProviders((const QnnInterface_t***)&provs, &numProviders);
  if (gpErr != QNN_SUCCESS) {
    fprintf(stderr, "[ERR] getProviders: code=0x%08x\n", (unsigned)gpErr);
    die(1);
  }
  if (!provs || !numProviders) { fprintf(stderr, "[ERR] getProviders returned no providers\n"); die(1); }
  QnnInterface_t prov;
  bool found = false;
  for (uint32_t i = 0; i < numProviders; i++) {
    const char* nm = provs[i]->providerName;
    printf("[prov] %u: %s core=%u.%u\n", i, nm ? nm : "(null)",
           provs[i]->apiVersion.coreApiVersion.major, provs[i]->apiVersion.coreApiVersion.minor);
    if (!found && nm && !strncmp(nm, "HTP", 3)) { prov = *provs[i]; found = true; }
  }
  if (!found) { prov = *provs[0]; found = true; }
  QNN_INTERFACE_VER_TYPE* I = &prov.QNN_INTERFACE_VER_NAME;
  Qnn_LogHandle_t logHandle = NULL;
  STAGE(ST_LOGCREATE);
  if (report(I, "logCreate", I->logCreate(logcb, lvl, &logHandle))) die(1);
  Qnn_BackendHandle_t backend = NULL;
  const QnnBackend_Config_t* bcfgs[] = {NULL};
  STAGE(ST_BACKENDCREATE);
  if (report(I, "backendCreate", I->backendCreate(logHandle, bcfgs, &backend))) die(1);
  Qnn_DeviceHandle_t device = NULL;
  const QnnDevice_Config_t* dcfgs[] = {NULL};
  STAGE(ST_DEVICECREATE);
  if (report(I, "deviceCreate(non-fatal)", I->deviceCreate(logHandle, dcfgs, &device))) device = NULL;
  perf_vote(I);
  Qnn_ContextHandle_t context = NULL;
  Qnn_GraphHandle_t graph = NULL;
  GraphInfoPtr_t* graphsInfo = NULL;
  uint32_t numGraphs = 0;
  const QnnContext_Config_t* ccfgs[] = {NULL};
  if (!strcmp(mode, "lib")) {
    STAGE(ST_DLOPEN_MODEL);
    void* hm = dlopen(target, RTLD_NOW | RTLD_LOCAL);
    if (!hm) { fprintf(stderr, "[ERR] dlopen model: %s\n", dlerror()); die(1); }
    ComposeFn_t compose = (ComposeFn_t)dlsym(hm, "QnnModel_composeGraphs");
    if (!compose) { fprintf(stderr, "[ERR] dlsym composeGraphs: %s\n", dlerror()); die(1); }
    STAGE(ST_CONTEXTCREATE);
    if (report(I, "contextCreate", I->contextCreate(backend, NULL, ccfgs, &context))) die(1);
    const QnnGraph_Config_t* dummyCfg = NULL;
    CfgNameFirst_t a; a.graphName = "model"; a.graphConfigs = &dummyCfg;
    CfgConfigsFirst_t b; b.graphConfigs = &dummyCfg; b.graphName = "model";
    int rc = -1;
    STAGE(ST_COMPOSE_NULL);
    rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context, NULL, 0, &graphsInfo, &numGraphs, false, logcb, lvl);
    printf("[compose] null-cfg rc=%d graphs=%u\n", rc, numGraphs);
    if (rc != 0 || !graphsInfo || !numGraphs) {
      graphsInfo = NULL; numGraphs = 0;
      STAGE(ST_COMPOSE_NAMEFIRST);
      rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context, (const void*)&a, 1, &graphsInfo, &numGraphs, false, logcb, lvl);
      printf("[compose] name-first rc=%d graphs=%u\n", rc, numGraphs);
    }
    if (rc != 0 || !graphsInfo || !numGraphs) {
      graphsInfo = NULL; numGraphs = 0;
      STAGE(ST_COMPOSE_CONFIGSFIRST);
      rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context, (const void*)&b, 1, &graphsInfo, &numGraphs, false, logcb, lvl);
      printf("[compose] configs-first rc=%d graphs=%u\n", rc, numGraphs);
    }
    if (rc != 0 || !graphsInfo || !numGraphs || !graphsInfo[0]) {
      fprintf(stderr, "[ERR] composeGraphs failed\n");
      die(1);
    }
    STAGE(ST_GRAPHINFO);
    GraphInfo_t* gi = graphsInfo[0];
    printf("[graph] name=%s inputs=%u outputs=%u\n", gi->graphName ? gi->graphName : "?",
           gi->numInputTensors, gi->numOutputTensors);
    if (!gi->numInputTensors || !gi->numOutputTensors) { fprintf(stderr, "[ERR] no io tensors\n"); die(1); }
    STAGE(ST_FILLINPUT);
    for (uint32_t i = 0; i < gi->numInputTensors; i++)
      if (fill_input_fp16(&gi->inputTensors[i], inRaw)) die(1);
    STAGE(ST_ALLOCOUTPUT);
    for (uint32_t i = 0; i < gi->numOutputTensors; i++)
      if (alloc_output(&gi->outputTensors[i])) die(1);
    double tf = now_ms();
    STAGE(ST_FINALIZE);
    if (report(I, "graphFinalize", I->graphFinalize(gi->graph, NULL, NULL))) die(1);
    printf("[finalize] %.0f ms\n", now_ms() - tf);
    double te = now_ms();
    STAGE(ST_EXECUTE);
    if (report(I, "graphExecute",
               I->graphExecute(gi->graph, gi->inputTensors, gi->numInputTensors,
                               gi->outputTensors, gi->numOutputTensors, NULL, NULL))) die(1);
    printf("[execute] %.1f ms\n", now_ms() - te);
    STAGE(ST_DUMP);
    dump_output(&gi->outputTensors[0], outRaw);
    if (argc > 5 && argv[5][0]) {
      size_t bsize = 0, written = 0;
      STAGE(ST_GETBINSIZE);
      if (report(I, "contextGetBinarySize", I->contextGetBinarySize(context, &bsize))) die(1);
      printf("[ctx] binary size %zu bytes\n", bsize);
      void* buf = malloc(bsize ? bsize : 1);
      STAGE(ST_GETBIN);
      if (report(I, "contextGetBinary", I->contextGetBinary(context, buf, bsize, &written))) die(1);
      STAGE(ST_SAVECTX);
      FILE* f = fopen(argv[5], "wb");
      if (!f) { perror(argv[5]); die(1); }
      fwrite(buf, 1, written, f);
      fclose(f);
      printf("[ctx] saved %s (%zu bytes)\n", argv[5], written);
    }
  } else {
    STAGE(ST_BIN_READ);
    FILE* f = fopen(target, "rb");
    if (!f) { perror(target); die(1); }
    fseek(f, 0, SEEK_END);
    size_t bsize = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc(bsize ? bsize : 1);
    if (fread(buf, 1, bsize, f) != bsize) { fprintf(stderr, "[ERR] short read %s\n", target); die(1); }
    fclose(f);
    printf("[bin] %s (%zu bytes)\n", target, bsize);
    if (argc < 6) { fprintf(stderr, "[ERR] bin mode needs <graphName>\n"); die(2); }
    // ---- libQnnSystem：解析 binary 元数据（张量自带真实 ID）----
    STAGE(ST_SYS_CREATE);
    void* hs = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!hs) { fprintf(stderr, "[ERR] dlopen libQnnSystem: %s\n", dlerror()); die(1); }
    GetSysProvidersFn_t getSysProviders = (GetSysProvidersFn_t)dlsym(hs, "QnnSystemInterface_getProviders");
    if (!getSysProviders) { fprintf(stderr, "[ERR] dlsym QnnSystemInterface_getProviders: %s\n", dlerror()); die(1); }
    QnnSystemInterface_t** sps = NULL;
    uint32_t nsps = 0;
    Qnn_ErrorHandle_t spErr = getSysProviders((const QnnSystemInterface_t***)&sps, &nsps);
    if (spErr != QNN_SUCCESS || !sps || !nsps || !sps[0]) {
      fprintf(stderr, "[ERR] system getProviders rc=0x%08x n=%u\n", (unsigned)spErr, nsps);
      die(1);
    }
    QnnSystemInterface_t si = *sps[0];
    QNN_SYSTEM_INTERFACE_VER_TYPE* S = &si.QNN_SYSTEM_INTERFACE_VER_NAME;
    if (!S->systemContextCreate || !S->systemContextGetBinaryInfo || !S->systemContextFree) {
      fprintf(stderr, "[ERR] system interface fn null\n");
      die(1);
    }
    QnnSystemContext_Handle_t sysCtx = NULL;
    if (report(I, "systemContextCreate", S->systemContextCreate(&sysCtx)) || !sysCtx) die(1);
    STAGE(ST_SYS_GETINFO);
    const QnnSystemContext_BinaryInfo_t* binfo = NULL;
    Qnn_ContextBinarySize_t biSize = 0;
    if (report(I, "systemContextGetBinaryInfo",
               S->systemContextGetBinaryInfo(sysCtx, (void*)buf, (uint64_t)bsize, &binfo, &biSize))) die(1);
    if (!binfo) { fprintf(stderr, "[ERR] null binary info\n"); die(1); }
    uint32_t ng = 0;
    const QnnSystemContext_GraphInfo_t* gsArr = NULL;
    switch ((int)binfo->version) {
      case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
        ng = binfo->contextBinaryInfoV3.numGraphs; gsArr = binfo->contextBinaryInfoV3.graphs; break;
      case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
        ng = binfo->contextBinaryInfoV2.numGraphs; gsArr = binfo->contextBinaryInfoV2.graphs; break;
      default:
        ng = binfo->contextBinaryInfoV1.numGraphs; gsArr = binfo->contextBinaryInfoV1.graphs; break;
    }
    printf("[sys] binaryInfo version=%d graphs=%u\n", (int)binfo->version, ng);
    if (!ng || !gsArr) { fprintf(stderr, "[ERR] no graphs in binary info\n"); die(1); }
    Qnn_Tensor_t* selIn = NULL; uint32_t selNin = 0;
    Qnn_Tensor_t* selOut = NULL; uint32_t selNout = 0;
    for (uint32_t g = 0; g < ng; g++) {
      const char* gname = NULL;
      Qnn_Tensor_t* gin = NULL; uint32_t gnin = 0;
      Qnn_Tensor_t* gout = NULL; uint32_t gnout = 0;
      if (gsArr[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        gname = gsArr[g].graphInfoV2.graphName;
        gnin = gsArr[g].graphInfoV2.numGraphInputs; gin = gsArr[g].graphInfoV2.graphInputs;
        gnout = gsArr[g].graphInfoV2.numGraphOutputs; gout = gsArr[g].graphInfoV2.graphOutputs;
      } else {
        // V1；V3 未知但 QNN 惯例新版本仅在尾部加字段，前缀与 V1 布局兼容
        if (gsArr[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3)
          printf("[sys] note: graph[%u] info version 3 (read as V1 prefix)\n", g);
        gname = gsArr[g].graphInfoV1.graphName;
        gnin = gsArr[g].graphInfoV1.numGraphInputs; gin = gsArr[g].graphInfoV1.graphInputs;
        gnout = gsArr[g].graphInfoV1.numGraphOutputs; gout = gsArr[g].graphInfoV1.graphOutputs;
      }
      printf("[sys] graph[%u] ver=%d name=%s inputs=%u outputs=%u\n", g, (int)gsArr[g].version,
             gname ? gname : "(null)", gnin, gnout);
      if (gname && !strcmp(gname, argv[5])) {
        selIn = gin; selNin = gnin; selOut = gout; selNout = gnout;
      }
    }
    if (!selIn || !selOut || !selNin || !selNout) {
      fprintf(stderr, "[ERR] graph %s not found or no io tensors\n", argv[5]);
      die(1);
    }
    STAGE(ST_BIN_TENSORS);
    if (selNin > 8) selNin = 8;
    if (selNout > 8) selNout = 8;
    const char* inDir = getenv("QNR_IN_DIR");   // bin 模式：每个输入从 <in_dir>/<名字>.raw 读（fp32）
    for (uint32_t i = 0; i < selNin; i++) {
      char path[1024];
      if (inDir) snprintf(path, sizeof(path), "%s/%s.raw", inDir, sanitize_name(selIn[i].v2.name));
      else snprintf(path, sizeof(path), "%s", inRaw);
      if (fill_input_fp16(&selIn[i], path)) die(1);
    }
    for (uint32_t i = 0; i < selNout; i++)
      if (alloc_output(&selOut[i])) die(1);
    STAGE(ST_BIN_CREATE);
    if (report(I, "contextCreateFromBinary",
               I->contextCreateFromBinary(backend, device, ccfgs, buf, bsize, &context, NULL))) die(1);
    STAGE(ST_BIN_RETRIEVE);
    if (report(I, "graphRetrieve", I->graphRetrieve(context, argv[5], &graph))) die(1);
    double te = now_ms();
    STAGE(ST_BIN_EXECUTE);
    if (report(I, "graphExecute", I->graphExecute(graph, selIn, selNin, selOut, selNout, NULL, NULL))) die(1);
    printf("[execute] %.1f ms\n", now_ms() - te);
    STAGE(ST_BIN_DUMP);
    const char* outDir = getenv("QNR_OUT_DIR");  // bin 模式：每个输出写 fp32 raw 到 <out_dir>/<名字>.raw
    if (outDir) {
      for (uint32_t i = 0; i < selNout; i++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s.raw", outDir, sanitize_name(selOut[i].v2.name));
        dump_output_fp32(&selOut[i], path);
      }
    } else {
      dump_output(&selOut[0], outRaw);
    }
    if (S->systemContextFree) S->systemContextFree(sysCtx);
  }
  printf("RUNNER_OK total=%.0f ms\n", now_ms() - t0);
  return 0;
}
