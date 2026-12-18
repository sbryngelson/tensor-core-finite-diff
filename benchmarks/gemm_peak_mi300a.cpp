#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define H(x) do{auto e=(x); if(e){printf("ERR %s:%d %d\n",__FILE__,__LINE__,(int)e); exit(1);}}while(0)
// usage: lt dtype(fp16|fp32|tf32) N zeros|rand seconds
int main(int argc,char**argv){
  const char*dt=argv[1]; int n=atoi(argv[2]); bool zeros=!strcmp(argv[3],"zeros"); double secs=atof(argv[4]);
  bool h=!strcmp(dt,"fp16"); hipDataType T=h?HIP_R_16F:HIP_R_32F;
  hipblasComputeType_t C=!strcmp(dt,"tf32")?HIPBLAS_COMPUTE_32F_FAST_TF32:HIPBLAS_COMPUTE_32F;
  size_t es=h?2:4, bytes=(size_t)n*n*es;
  void*a,*b,*c,*ws; size_t wsz=256<<20; H(hipMalloc(&a,bytes));H(hipMalloc(&b,bytes));H(hipMalloc(&c,bytes));H(hipMalloc(&ws,wsz));
  std::vector<char> hb(bytes,0);
  if(!zeros){ for(size_t i=0;i<(size_t)n*n;i++){ float v=(rand()/(float)RAND_MAX-0.5f);
      if(h){ _Float16 x=(_Float16)v; memcpy(&hb[i*2],&x,2);} else memcpy(&hb[i*4],&v,4);} }
  H(hipMemcpy(a,hb.data(),bytes,hipMemcpyHostToDevice));H(hipMemcpy(b,hb.data(),bytes,hipMemcpyHostToDevice));
  hipblasLtHandle_t hd; H(hipblasLtCreate(&hd));
  hipblasLtMatmulDesc_t md; H(hipblasLtMatmulDescCreate(&md,C,HIP_R_32F));
  hipblasLtMatrixLayout_t la,lb,lc; H(hipblasLtMatrixLayoutCreate(&la,T,n,n,n));H(hipblasLtMatrixLayoutCreate(&lb,T,n,n,n));H(hipblasLtMatrixLayoutCreate(&lc,T,n,n,n));
  hipblasLtMatmulPreference_t pf; H(hipblasLtMatmulPreferenceCreate(&pf));
  H(hipblasLtMatmulPreferenceSetAttribute(pf,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz)));
  hipblasLtMatmulHeuristicResult_t res[8]; int ret=0;
  H(hipblasLtMatmulAlgoGetHeuristic(hd,md,la,lb,lc,lc,pf,8,res,&ret));
  if(!ret){printf("no algo for %s\n",dt);return 1;}
  float al=1,be=0; hipStream_t s=0; hipEvent_t e0,e1; hipEventCreate(&e0);hipEventCreate(&e1);
  double best=0; int bi=0;
  for(int k=0;k<ret;k++){ // try each returned algo briefly, keep best
    for(int i=0;i<5;i++) if(hipblasLtMatmul(hd,md,&al,a,la,b,lb,&be,c,lc,c,lc,&res[k].algo,ws,wsz,s)) goto next;
    hipDeviceSynchronize(); hipEventRecord(e0,s);
    for(int i=0;i<20;i++) hipblasLtMatmul(hd,md,&al,a,la,b,lb,&be,c,lc,c,lc,&res[k].algo,ws,wsz,s);
    hipEventRecord(e1,s); hipEventSynchronize(e1); {float ms; hipEventElapsedTime(&ms,e0,e1);
    double t=2.0*n*n*n*20/(ms*1e-3)/1e12; if(t>best){best=t;bi=k;}}
    next:;
  }
  // sustained run with best algo
  std::vector<double> r; double tot=0;
  while(tot<secs){ hipEventRecord(e0,s); for(int i=0;i<20;i++) hipblasLtMatmul(hd,md,&al,a,la,b,lb,&be,c,lc,c,lc,&res[bi].algo,ws,wsz,s);
    hipEventRecord(e1,s); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms,e0,e1); tot+=ms*1e-3; r.push_back(2.0*n*n*n*20/(ms*1e-3)/1e12);}
  size_t k=r.size()/4?r.size()/4:1; double ea=0,la_=0; for(size_t i=0;i<k;i++){ea+=r[i];la_+=r[r.size()-1-i];}
  printf("RESULT %s N=%d %s: algos=%d early=%.0f late=%.0f TFLOPS\n",dt,n,argv[3],ret,ea/k,la_/k);
}
