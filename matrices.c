#include "engine.h"
#include <stdio.h>
#include <string.h>
static void show(const char *name, Matrix m){
    puts(name);
    for(size_t i=0;i<m.rows;i++){
        printf("[");
        for(size_t j=0;j<m.cols;j++) printf("%5g",m.data[i*m.cols+j]);
        puts(" ]");
    }
}
int main(void){
    static Model model;
    Workspace w={0};
    Tensor ref={0}, fast={0};
    char line[1600];
    int status=1;
    if(!fgets(line,sizeof line,stdin) || strspn(line,"1234")!=3 || line[3]!='\n'){
        fputs("Copy both matrices from matrices.html first.\n",stderr);return 1;
    }
    size_t m=line[0]-'0', k=line[1]-'0', n=line[2]-'0', shape[]={m,n};
    float values[32];
    Matrix a={m,k,values}, b={k,n,values+m*k};
    if(!model_load(&model,"model.bin") || !workspace_init(&w) ||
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
        if(!forward(&model,&w,pixels,1,FAST)) goto done;
        int digit=argmax(w.y.data);
        values[i]=(float)digit;
        size_t pos=i<m*k?i:i-m*k, cols=i<m*k?k:n;
        printf("%c[%zu,%zu] = %d   %.2f%%\n",i<m*k?'A':'B',pos/cols+1,pos%cols+1,digit,100*w.y.data[digit]);
    }
    show("A",a);show("B",b);
    if(!matmul(a,b,&ref,REFERENCE)||!matmul(a,b,&fast,FAST)) goto done;
    show("A x B",(Matrix){m,n,fast.data});
    printf("C[1,1] = ");
    for(size_t i=0;i<k;i++) printf("%s%g * %g",i?" + ":"",values[i],b.data[i*n]);
    printf(" = %g\n",fast.data[0]);
    for(size_t i=0;i<m*n;i++) if(ref.data[i]!=fast.data[i]) goto done;
    puts("PASS: reference == fast");status=0;
done:
    if(status) fputs("Check model.bin, input pixels and matrix calculation.\n",stderr);
    tensor_free(&ref);tensor_free(&fast);workspace_free(&w);return status;
}
