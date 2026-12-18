// qnn_runner.c —— 自写 QNN 加载器（bionic, aarch64, QNN 2.40 头文件）：
//   lib 模式: dlopen 模型库 → QnnModel_composeGraphs（补丁库自动跳过节点预检）→ 设输入(fp32→fp16)
//             → graphFinalize → graphExecute → 存输出（可选保存 context binary）
//   bin 模式: contextCreateFromBinary → graphRetrieve → 设输入 → graphExecute → 存输出
// 用法:
//   qnn_runner lib <lib.so>  <in.raw> <out.raw> [save_ctx.bin]
//   qnn_runner bin <ctx.bin> <in.raw> <out.raw> <graphName> <inName> <inDims> <outName> <outDims>
//   dims 形如 1,3,32,32；输入 raw 为 fp32（自动转 fp16），输出按张量数据类型原样落盘（fp16）
// 环境变量 QNR_LOG=verbose|info|warn|error 控制后端日志级别（默认 warn）
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

// 封装层（share/QNN/converter/jni/QnnWrapperUtils.hpp）里的结构，布局与生成库 ABI 一致
typedef struct { const QnnGraph_Config_t** graphConfigs; const char* graphName; } GraphConfigInfoB_t;
typedef struct { const char* graphName; const QnnGraph_Config_t** graphConfigs; } GraphConfigInfoA_t;
typedef struct {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
} GraphInfo_t;
typedef GraphInfo_t* GraphInfoPtr_t;
typedef int (*ComposeFn_t)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
                           const void*, uint32_t, GraphInfoPtr_t**, uint32_t*,
                           bool, QnnLog_Callback_t, QnnLog_Level_t);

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
// 4096 对齐分配（posix_memalign 自 API 17 可用；aligned_alloc 需 API 28）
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
static int report(const char* step, Qnn_ErrorHandle_t err) {
  if (err == QNN_SUCCESS) return 0;
  fprintf(stderr, "[ERR] %s: code=0x%08x\n", step, (unsigned)err);
  return 1;
}
// 读 fp32 raw → 按 fp16 填充 clientBuf；返回 0 成功
static int fill_input_fp16(Qnn_Tensor_t* t, const char* path) {
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  if (isz != 2 || t->v2.dataType != QNN_DATATYPE_FLOAT_16) {
    fprintf(stderr, "[ERR] input %s dataType not fp16 (%d)\n", t->v2.name, t->v2.dataType);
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
  printf("[in ] %s rank=%u dims[0..2]=%u,%u,%u elems=%zu bytes=%u\n", t->v2.name, t->v2.rank,
         t->v2.dimensions[0], t->v2.rank > 1 ? t->v2.dimensions[1] : 0, t->v2.rank > 2 ? t->v2.dimensions[2] : 0,
         el, t->v2.clientBuf.dataSize);
  return 0;
}
static int alloc_output(Qnn_Tensor_t* t) {
  size_t el = tensor_elems(t), isz = itemsize(t->v2.dataType);
  uint8_t* buf = aalloc(el * isz);
  if (!buf) { fprintf(stderr, "[ERR] oom\n"); return 1; }
  memset(buf, 0, el * isz);
  t->v2.clientBuf.data = buf;
  t->v2.clientBuf.dataSize = (uint32_t)(el * isz);
  printf("[out] %s rank=%u dims[0..2]=%u,%u,%u elems=%zu dtype=%d bytes=%u\n", t->v2.name, t->v2.rank,
         t->v2.dimensions[0], t->v2.rank > 1 ? t->v2.dimensions[1] : 0, t->v2.rank > 2 ? t->v2.dimensions[2] : 0,
         el, t->v2.dataType, t->v2.clientBuf.dataSize);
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
  // 位置化初始化（与生成的 model.cpp 同款写法，不依赖字段名）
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
int main(int argc, char** argv) {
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
  void* hb = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
  if (!hb) { fprintf(stderr, "[ERR] dlopen libQnnHtp: %s\n", dlerror()); return 1; }
  QnnInterface_t** (*getProviders)(void) =
      (QnnInterface_t** (*)(void))dlsym(hb, "QnnInterface_getProviders");
  if (!getProviders) { fprintf(stderr, "[ERR] dlsym getProviders: %s\n", dlerror()); return 1; }
  QnnInterface_t** provs = getProviders();
  QnnInterface_t prov;
  bool found = false;
  for (int i = 0; provs && provs[i]; i++) {
    printf("[prov] %d: %s\n", i, provs[i]->providerName ? provs[i]->providerName : "(null)");
    if (!found && provs[i]->providerName && !strncmp(provs[i]->providerName, "QnnHtp", 6)) {
      prov = *provs[i];
      found = true;
    }
  }
  if (!found) { fprintf(stderr, "[ERR] no QnnHtp provider\n"); return 1; }
  QNN_INTERFACE_VER_TYPE* I = &prov.QNN_INTERFACE_VER_NAME;
  Qnn_LogHandle_t logHandle = NULL;
  if (report("logCreate", I->logCreate(logcb, lvl, &logHandle))) return 1;
  Qnn_BackendHandle_t backend = NULL;
  const QnnBackend_Config_t* bcfgs[] = {NULL};
  if (report("backendCreate", I->backendCreate(logHandle, bcfgs, &backend))) return 1;
  Qnn_DeviceHandle_t device = NULL;
  const QnnDevice_Config_t* dcfgs[] = {NULL};
  if (report("deviceCreate", I->deviceCreate(logHandle, dcfgs, &device))) return 1;
  Qnn_ContextHandle_t context = NULL;
  Qnn_GraphHandle_t graph = NULL;
  GraphInfoPtr_t* graphsInfo = NULL;
  uint32_t numGraphs = 0;
  const QnnContext_Config_t* ccfgs[] = {NULL};
  if (!strcmp(mode, "lib")) {
    void* hm = dlopen(target, RTLD_NOW | RTLD_LOCAL);
    if (!hm) { fprintf(stderr, "[ERR] dlopen model: %s\n", dlerror()); return 1; }
    ComposeFn_t compose = (ComposeFn_t)dlsym(hm, "QnnModel_composeGraphs");
    if (!compose) { fprintf(stderr, "[ERR] dlsym composeGraphs: %s\n", dlerror()); return 1; }
    if (report("contextCreate", I->contextCreate(backend, NULL, ccfgs, &context))) return 1;
    // 三种配置布局依次尝试（封装层 getQnnGraphConfigFromInfo 的结构兼容；单图时 NULL 配置即可走默认）
    GraphConfigInfoA_t a; a.graphName = "model"; a.graphConfigs = NULL;
    GraphConfigInfoB_t b; b.graphConfigs = NULL; b.graphName = "model";
    int rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context,
                     (const GraphConfigInfoA_t* []){&a}, 1,
                     &graphsInfo, &numGraphs, false, logcb, lvl);
    printf("[compose] layoutA rc=%d graphs=%u\n", rc, numGraphs);
    if (rc != 0 || !graphsInfo || !numGraphs) {
      graphsInfo = NULL; numGraphs = 0;
      rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context,
                   (const GraphConfigInfoB_t* []){&b}, 1,
                   &graphsInfo, &numGraphs, false, logcb, lvl);
      printf("[compose] layoutB rc=%d graphs=%u\n", rc, numGraphs);
    }
    if (rc != 0 || !graphsInfo || !numGraphs) {
      graphsInfo = NULL; numGraphs = 0;
      rc = compose(backend, prov.QNN_INTERFACE_VER_NAME, context, NULL, 0,
                   &graphsInfo, &numGraphs, false, logcb, lvl);
      printf("[compose] nullcfg rc=%d graphs=%u\n", rc, numGraphs);
    }
    if (rc != 0 || !graphsInfo || !numGraphs || !graphsInfo[0]) {
      fprintf(stderr, "[ERR] composeGraphs failed\n");
      return 1;
    }
    GraphInfo_t* gi = graphsInfo[0];
    printf("[graph] name=%s inputs=%u outputs=%u\n", gi->graphName ? gi->graphName : "?",
           gi->numInputTensors, gi->numOutputTensors);
    for (uint32_t i = 0; i < gi->numInputTensors; i++)
      if (fill_input_fp16(&gi->inputTensors[i], inRaw)) return 1;
    for (uint32_t i = 0; i < gi->numOutputTensors; i++)
      if (alloc_output(&gi->outputTensors[i])) return 1;
    double tf = now_ms();
    if (report("graphFinalize", I->graphFinalize(gi->graph, NULL, NULL))) return 1;
    printf("[finalize] %.0f ms\n", now_ms() - tf);
    double te = now_ms();
    if (report("graphExecute",
               I->graphExecute(gi->graph, gi->inputTensors, gi->numInputTensors,
                               gi->outputTensors, gi->numOutputTensors, NULL, NULL))) return 1;
    printf("[execute] %.1f ms\n", now_ms() - te);
    dump_output(&gi->outputTensors[0], outRaw);
    if (argc > 5 && argv[5][0]) {
      size_t bsize = 0;
      if (report("contextGetBinarySize", I->contextGetBinarySize(context, &bsize))) return 1;
      void* buf = malloc(bsize);
      size_t written = 0;
      if (report("contextGetBinary", I->contextGetBinary(context, buf, bsize, &written))) return 1;
      FILE* f = fopen(argv[5], "wb");
      if (!f) { perror(argv[5]); return 1; }
      fwrite(buf, 1, written, f);
      fclose(f);
      printf("[ctx] saved %s (%zu bytes)\n", argv[5], written);
    }
  } else {
    FILE* f = fopen(target, "rb");
    if (!f) { perror(target); return 1; }
    fseek(f, 0, SEEK_END);
    size_t bsize = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc(bsize);
    if (fread(buf, 1, bsize, f) != bsize) { fprintf(stderr, "[ERR] short read %s\n", target); return 1; }
    fclose(f);
    printf("[bin] %s (%zu bytes)\n", target, bsize);
    if (report("contextCreateFromBinary",
               I->contextCreateFromBinary(backend, device, ccfgs, buf, bsize, &context, NULL))) return 1;
    if (argc < 10) { fprintf(stderr, "[ERR] bin mode needs graphName inName inDims outName outDims\n"); return 2; }
    if (report("graphRetrieve", I->graphRetrieve(context, argv[5], &graph))) return 1;
    uint32_t ind[8], oud[8], inr, outr;
    parse_dims(argv[7], ind, &inr);
    parse_dims(argv[9], oud, &outr);
    Qnn_Tensor_t tin, tout;
    build_tensor(&tin, argv[6], ind, inr, QNN_TENSOR_TYPE_APP_WRITE);
    build_tensor(&tout, argv[8], oud, outr, QNN_TENSOR_TYPE_APP_READ);
    if (fill_input_fp16(&tin, inRaw)) return 1;
    if (alloc_output(&tout)) return 1;
    double te = now_ms();
    if (report("graphExecute", I->graphExecute(graph, &tin, 1, &tout, 1, NULL, NULL))) return 1;
    printf("[execute] %.1f ms\n", now_ms() - te);
    dump_output(&tout, outRaw);
  }
  printf("RUNNER_OK total=%.0f ms\n", now_ms() - t0);
  return 0;
}
