#define _POSIX_C_SOURCE 200809L
#include "src/engine.h"
#include <stdio.h>
#include <math.h>
#include <string.h>

static int align_ink(uint8_t *p){
    double mass=0,cx=0,cy=0;
    for(int i=0;i<D;i++){mass+=p[i];cx+=p[i]*(i%28);cy+=p[i]*(i/28);}
    if(!mass)return 0;
    double dx=.5*(cx/mass-13.5),dy=.5*(cy/mass-13.5);
    uint8_t out[D]={0};
    for(int j=0;j<28;j++)for(int i=0;i<28;i++){
        double x=i+dx,y=j+dy;
        int a=(int)floor(x),b=(int)floor(y);
        x-=a;y-=b;
        double v=0;
        for(int u=0;u<2;u++)for(int t=0;t<2;t++)
            if(a+u>=0&&a+u<28&&b+t>=0&&b+t<28)
                v+=p[(b+t)*28+a+u]*(u?x:1-x)*(t?y:1-y);
        out[j*28+i]=(uint8_t)lround(v);
    }
    memcpy(p,out,D);return 1;
}

static void show(const char *name, Matrix m){
    puts(name);
    for(size_t i=0;i<m.rows;i++){
        printf("[");
        for(size_t j=0;j<m.cols;j++) printf("%5g",m.data[i*m.cols+j]);
        puts(" ]");
    }
}
#include <time.h>
static double measure(Matrix a,Matrix b,Tensor *out,Kernel mode){
    struct timespec begin,end;
    if(clock_gettime(CLOCK_MONOTONIC,&begin))return -1;
    for(int i=0;i<16;i++)if(!matmul(a,b,out,mode))return -1;
    if(clock_gettime(CLOCK_MONOTONIC,&end))return -1;
    return ((end.tv_sec-begin.tv_sec)*1000.0+(end.tv_nsec-begin.tv_nsec)*1e-6)/16;
}
static double median(double *v){
    for(int i=1;i<7;i++)for(int j=i;j>0&&v[j]<v[j-1];j--){
        double temp=v[j];v[j]=v[j-1];v[j-1]=temp;
    }
    return v[3];
}
static int benchmark(const Model *model,float *images,size_t count){
    for(size_t i=count;i<BATCH;i++)memcpy(images+i*D,images+(i%count)*D,D*sizeof(float));
    Matrix x={BATCH,D,images},w={D,H,model->w1};
    size_t dims[]={BATCH,H};Tensor u={0},v={0};int ok=0;
    double a[7],b[7];
    if(!tensor_init(&u,2,dims)||!tensor_init(&v,2,dims))goto done;
    if(!matmul(x,w,&u,REFERENCE)||!matmul(x,w,&v,FAST))goto done;
    float err=0;
    for(size_t i=0;i<BATCH*H;i++){
        float diff=fabsf(u.data[i]-v.data[i]);
        if(!isfinite(diff)||diff>1e-5f)goto done;
        if(diff>err)err=diff;
    }
    for(int i=0;i<7;i++){
        if(i%2==0){a[i]=measure(x,w,&u,REFERENCE);b[i]=measure(x,w,&v,FAST);}
        else{b[i]=measure(x,w,&v,FAST);a[i]=measure(x,w,&u,REFERENCE);}
        if(a[i]<=0||b[i]<=0)goto done;
    }
    double slow=median(a),fast=median(b);
    printf("\n2. First layer matmul only: (64 x 784) * (784 x 64)\n");
    printf("Repeated drawings | max abs error: %g | median of 7 runs\n",err);
    printf("REFERENCE i-j-k: %.4f ms\nFAST      i-k-j: %.4f ms\nSpeedup: %.2fx\n",slow,fast,slow/fast);
    ok=1;
done:
    tensor_free(&u);tensor_free(&v);return ok;
}

int main(void){
    static float images[BATCH*D];
    static Model model;
    Workspace w={0};
    Tensor ref={0}, fast={0};
    char line[1600];
    int status=1;
    if(!fgets(line,sizeof line,stdin) || strspn(line,"1234")!=3 || line[3]!='\n'){
        fputs("Copy both matrices from pen.html first.\n",stderr);return 1;
    }
    size_t m=line[0]-'0', k=line[1]-'0', n=line[2]-'0', shape[]={m,n};
    float values[32];
    Matrix a={m,k,values}, b={k,n,values+m*k};
    if(!model_load(&model,"pen.bin") || !workspace_init(&w) ||
       !tensor_init(&ref,2,shape) || !tensor_init(&fast,2,shape)) goto done;
    for(size_t i=0;i<m*k+k*n;i++){
        uint8_t pixels[D];
        if(!fgets(line,sizeof line,stdin) || strspn(line,"0123456789abcdefABCDEF")!=2*D ||
           strcspn(line,"\r\n")!=2*D) goto done;
        for(size_t j=0;j<D;j++){
            unsigned v;
            if(sscanf(line+2*j,"%2x",&v)!=1) goto done;
            pixels[j]=(uint8_t)v;
        }
        if(!align_ink(pixels)||!forward(&model,&w,pixels,1,FAST)) goto done;
        for(int j=0;j<D;j++)images[i*D+j]=pixels[j]/255.f;
        int digit=argmax(w.y.data);
        values[i]=(float)digit;
        size_t pos=i<m*k?i:i-m*k, cols=i<m*k?k:n;
        printf("%c[%zu,%zu] = %d   %.2f%%\n",i<m*k?'A':'B',pos/cols+1,pos%cols+1,digit,100*w.y.data[digit]);
    }
    show("A",a);show("B",b);
    if(!matmul(a,b,&ref,REFERENCE)||!matmul(a,b,&fast,FAST)) goto done;
    puts("\n1. A x B: recognized values");
    printf("%-29s%s\n","REFERENCE (i-j-k)","FAST (i-k-j)");
    for(size_t i=0;i<m;i++){
        printf("[");
        for(size_t j=0;j<n;j++)printf("%5g",ref.data[i*n+j]);
        printf(" ]%*s[",26-(int)n*5,"");
        for(size_t j=0;j<n;j++)printf("%5g",fast.data[i*n+j]);
        puts(" ]");
    }
    printf("C[1,1] = ");
    for(size_t i=0;i<k;i++) printf("%s%g * %g",i?" + ":"",values[i],b.data[i*n]);
    printf(" = %g\n",fast.data[0]);
    for(size_t i=0;i<m*n;i++) if(ref.data[i]!=fast.data[i]) goto done;
    puts("PASS: reference == fast");
    if(!benchmark(&model,images,m*k+k*n))goto done;
    status=0;
done:
    if(status) fputs("Check pen.bin, input pixels and matrix calculation.\n",stderr);
    tensor_free(&ref);tensor_free(&fast);workspace_free(&w);return status;
}
