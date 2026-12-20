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

#include <math.h>
#define PROFILE "build/handwriting.dat"
static double similarity(const uint8_t *a,const uint8_t *b){
    double aa=0,bb=0,best=0;
    for(int i=0;i<D;i++){aa+=a[i]*a[i];bb+=b[i]*b[i];}
    if(!aa||!bb)return 0;
    for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++){
        double dot=0;
        for(int y=1;y<27;y++)for(int x=1;x<27;x++)
            dot+=a[y*28+x]*b[(y+dy)*28+x+dx];
        if(dot>best)best=dot;
    }
    return best/sqrt(aa*bb);
}
static int personal(const uint8_t *x){
    FILE *f=fopen(PROFILE,"rb");
    if(!f)return -1;
    double scores[10]={0};
    uint8_t buf[D+1];
    while(fread(buf,1,sizeof buf,f)==sizeof buf){
        if(buf[0]>=10) continue;
        double score=similarity(x,buf+1);
        if(score>scores[buf[0]])scores[buf[0]]=score;
    }
    fclose(f);
    int top=0;
    for(int j=1;j<10;j++)if(scores[j]>scores[top])top=j;
    if(scores[top]<0.86)return -1;
    for(int j=0;j<10;j++)if(j!=top && scores[j]+0.05>scores[top])return -1;
    return top;
}
static int learn(const uint8_t *x,int digit){
    uint8_t buf[D+1];buf[0]=(uint8_t)digit;memcpy(buf+1,x,D);
    FILE *f=fopen(PROFILE,"ab");
    if(!f)return 0;
    int ok=fwrite(buf,1,sizeof buf,f)==sizeof buf;
    return fclose(f)==0 && ok;
}
int main(int argc,char **argv){
    if(argc>2)return 1;
    FILE *input=argc==2?fopen(argv[1],"r"):stdin;
    if(!input){perror("input");return 1;}
    uint8_t samples[32][D];

    static Model model;
    Workspace w={0};
    Tensor ref={0}, fast={0};
    char line[1600];
    int status=1;
    if(!fgets(line,sizeof line,input) || strspn(line,"1234")!=3 || line[3]!='\n'){
        fputs("Copy both matrices from matrices.html first.\n",stderr);return 1;
    }
    size_t m=line[0]-'0', k=line[1]-'0', n=line[2]-'0', shape[]={m,n};
    float values[32];
    Matrix a={m,k,values}, b={k,n,values+m*k};
    if(!model_load(&model,"model.bin") || !workspace_init(&w) ||
       !tensor_init(&ref,2,shape) || !tensor_init(&fast,2,shape)) goto done;
    for(size_t i=0;i<m*k+k*n;i++){
        uint8_t *pixels=samples[i];
        if(!fgets(line,sizeof line,input) || strspn(line,"0123456789abcdefABCDEF")!=2*D ||
           strcspn(line,"\r\n")!=2*D) goto done;
        for(size_t j=0;j<D;j++){
            unsigned v;
            if(sscanf(line+2*j,"%2x",&v)!=1) goto done;
            pixels[j]=(uint8_t)v;
        }
        if(!forward(&model,&w,pixels,1,FAST)) goto done;
        int digit=argmax(w.y.data);
        int match=personal(pixels);
        values[i]=(float)(match<0?digit:match);
        size_t pos=i<m*k?i:i-m*k, cols=i<m*k?k:n;
        printf("%c[%zu,%zu] = %d   %.2f%% (net)",i<m*k?'A':'B',pos/cols+1,pos%cols+1,digit,100*w.y.data[digit]);
        if(match>=0)printf(" -> %d (personal sample)",match);
        putchar('\n');
    }

    show("A",a);show("B",b);
    if(input!=stdin){
        fclose(input);
        puts("Check A and B. Enter = keep. To correct, type BOTH matrices, row by row.");
        printf("Example format: %zu digits for A, then %zu for B (spaces optional): ",m*k,k*n);
        fflush(stdout);
        if(!fgets(line,sizeof line,stdin))goto done;
        size_t count=0;int labels[32];
        for(char *q=line;*q;q++){
            if(strchr(" \t\r\n",*q))continue;
            if(*q<'0'||*q>'9'||count>=m*k+k*n)goto done;
            labels[count++]=*q-'0';
        }
        if(count && count!=m*k+k*n){puts("Wrong digit count. Nothing saved.");goto done;}
        if(count){
            for(size_t i=0;i<count;i++)values[i]=(float)labels[i];
            show("Confirmed A",a);show("Confirmed B",b);
            printf("Save these labelled samples locally? [y/N] ");fflush(stdout);
            if(fgets(line,sizeof line,stdin)&&!strcmp(line,"y\n")){
                for(size_t i=0;i<count;i++)if(!learn(samples[i],labels[i]))goto done;
                puts("Saved in " PROFILE);
            }
        }
    }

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
