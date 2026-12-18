// qnn_runner.c —— 自写 QNN 加载器 v7（bionic, aarch64, QNN 2.40 头文件）
// v7 修正：
//   1) deviceGetInfrastructure 真实签名为 (const QnnDevice_Infrastructure_t*)——QnnDevice_Infrastructure_t
//      本身是不透明指针；调用后把返回指针强转为 QnnHtpDevice_PerfInfrastructure_t*（QnnHtpDevice.h 注释明确此用法）。
//   2) HTP 性能投票补齐（v4 缺失导致 DSP graph prepare 报 6020 / Failed to initialize graph memory；
//      net-run/ctxgen 默认都投 burst 票）：createPowerConfigId(0,0,&id) → setPowerConfig(id, cfgs)。
//      依次尝试：DCVS_V3(关 DCVS+电压角拉满+sleepLatency40) + RPC延迟100us → 仅 DCVS → 仅 RPC；全部非致命并打印错误码。
//      环境变量 QNR_PERF=burst(默认)|rpc|none 可跳过/缩减排票，便于不重编译做对照。
//   3) 修掉 const 限定警告（dummyCfg 改为 const QnnGraph_Config_t*）。
// 其余保持：无缓冲 stdout + stderr 阶段标记；compose 依次尝试无配置/两种结构布局；错误 _exit；
// 输入 raw 须按图张量布局（tiny 为 NHWC [1,32,32,3]），fp32→fp16；输出按张量类型原样落盘。
// 用法:
//   qnn_runner lib <lib.so>  <in.raw> <out.raw> [save_ctx.bin]
//   qnn_runner bin <ctx.bin> <in.raw> <out.raw> <graphName> <inName> <inDims> <outName> <outDims>
//   dims 形如 1,32,32,3；QNR_LOG=verbose|info|warn|error（默认 warn）
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <time.h>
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
typedef int (*ComposeFn_t)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
                           const void*, uint32_t, GraphInfoPtr_t**, uint32_t*,
                           bool, QnnLog_Callback_t, QnnLog_Level_t);

enum {
  ST_INIT, ST_DLOPEN_HTP, ST_GETPROV, ST_LOGCREATE, ST_BACKENDCREATE, ST_DEVICECREATE,
  ST_PERF, ST_DLOPEN_MODEL, ST_CONTEXTCREATE, ST_COMPOSE_NULL, ST_COMPOSE_NAMEFIRST, ST_COMPOSE_CONFIGSFIRST,
  ST_GRAPHINFO, ST_FILLINPUT, ST_ALLOCOUTPUT, ST_FINALIZE, ST_EXECUTE, ST_DUMP,
  ST_GETBINSIZE, ST_GETBIN, ST_SAVECTX,
  ST_BIN_READ, ST_BIN_CREATE, ST_BIN_RETRIEVE, ST_BIN_TENSORS, ST_BIN_EXECUTE, ST_BIN_DUMP, ST_MAX
};
static const char* kStages[ST_MAX] = {
  "init", "dlopen libQnnHtp", "getProviders", "logCreate", "backendCreate", "deviceCreate",
  "perf vote", "dlopen model", "contextCreate", "compose(null cfg)", "compose(name-first cfg)", "compose(configs-first cfg)",
  "graphInfo", "fill input", "alloc output", "graphFinalize", "graphExecute", "dump output",
  "contextGetBinarySize", "contextGetBinary", "save ctx",
  "bin read", "bin createFromBinary", "bin graphRetrieve", "bin build tensors", "bin graphExecute", "bin dump"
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
static int fill_input_fp16(Qnn_Tensor_t* t, const char* path) {
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  printf("[in ] %s type=%d dtype=%d ", t->v2.name, (int)t->v2.type, (int)t->v2.dataType);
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
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  uint8_t* buf = aalloc(el * isz);
  if (!buf) { fprintf(stderr, "[ERR] oom\n"); return 1; }
  memset(buf, 0, el * isz);
  t->v2.clientBuf.data = buf;
  t->v2.clientBuf.dataSize = (uint32_t)(el * isz);
  printf("[out] %s type=%d dtype=%d ", t->v2.name, (int)t->v2.type, (int)t->v2.dataType);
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
static void parse_dims(const char* s, uint32_t* dims, uint32_t* rank) {
  *rank = 0;
  const char* p = s;
  while (*p && *rank < 8) {
    dims[(*rank)++] = (uint32_t)strtoul(p, (char**)&p, 10);
    if (*p == ',') p++;
  }
}
static void build_tensor(Qnn_Tensor_t* t, const char* name, const uint32_t* dims, uint32_t rank,
                        Qnn_TensorType_t type) {
  memset(t, 0, sizeof(*t));
  t->version = QNN_TENSOR_VERSION_2;
  t->v2.id = 0;
  t->v2.name = name;
  t->v2.type = type;
  t->v2.dataFormat = QNN_TENSOR_DATA_FORMAT_DENSE;
  t->v2.dataType = QNN_DATATYPE_FLOAT_16;
  Qnn_QuantizeParams_t qp = { QNN_DEFINITION_UNDEFINED,
                              QNN_QUANTIZATION_ENCODING_UNDEFINED,
                              { .scaleOffsetEncoding = { .scale = 0.0f, .offset = 0 } } };
  t->v2.quantizeParams = qp;
  Qnn_SparseParams_t sp = { QNN_SPARSE_LAYOUT_UNDEFINED,
                            { .hybridCoo = { .numSpecifiedElements = 0, .numSparseDimensions = 0 } } };
  t->v2.sparseParams = sp;
  t->v2.rank = rank;
  t->v2.dimensions = (uint32_t*)dims;
  t->v2.memType = QNN_TENSORMEMTYPE_RAW;
  t->v2.clientBuf.data = NULL;
  t->v2.clientBuf.dataSize = 0;
  t->v2.isDynamicDimensions = NULL;
  t->v2.isProduced = 0;
}
static int perf_apply(QnnHtpDevice_PerfInfrastructure_t* pi, uint32_t cfgId,
                      const QnnHtpPerfInfrastructure_PowerConfig_t** cfgs, const char* tag) {
  Qnn_ErrorHandle_t se = pi->setPowerConfig(cfgId, cfgs);
  printf("[perf] setPowerConfig(%s) rc=0x%08x\n", tag, (unsigned)se);
  return se == QNN_SUCCESS;
}
// HTP 性能投票（签名与用法取自设备 2.40 头文件原文）：不透明指针出参 + 强转
static void perf_vote(QNN_INTERFACE_VER_TYPE* I) {
  STAGE(ST_PERF);
  printf("[perf] v7 vote\n");
  const char* mode = getenv("QNR_PERF");  // burst(默认) | rpc | none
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
            "  %s bin <ctx.bin> <in.raw> <out.raw> <graphName> <inName> <inDims> <outName> <outDims>\n",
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
    if (argc < 10) { fprintf(stderr, "[ERR] bin mode needs graphName inName inDims outName outDims\n"); die(2); }
    STAGE(ST_BIN_CREATE);
    if (report(I, "contextCreateFromBinary",
               I->contextCreateFromBinary(backend, device, ccfgs, buf, bsize, &context, NULL))) die(1);
    STAGE(ST_BIN_RETRIEVE);
    if (report(I, "graphRetrieve", I->graphRetrieve(context, argv[5], &graph))) die(1);
    STAGE(ST_BIN_TENSORS);
    uint32_t ind[8], oud[8], inr, outr;
    parse_dims(argv[7], ind, &inr);
    parse_dims(argv[9], oud, &outr);
    Qnn_Tensor_t tin, tout;
    build_tensor(&tin, argv[6], ind, inr, QNN_TENSOR_TYPE_APP_WRITE);
    build_tensor(&tout, argv[8], oud, outr, QNN_TENSOR_TYPE_APP_READ);
    if (fill_input_fp16(&tin, inRaw)) die(1);
    if (alloc_output(&tout)) die(1);
    double te = now_ms();
    STAGE(ST_BIN_EXECUTE);
    if (report(I, "graphExecute", I->graphExecute(graph, &tin, 1, &tout, 1, NULL, NULL))) die(1);
    printf("[execute] %.1f ms\n", now_ms() - te);
    STAGE(ST_BIN_DUMP);
    dump_output(&tout, outRaw);
  }
  printf("RUNNER_OK total=%.0f ms\n", now_ms() - t0);
  return 0;
}
