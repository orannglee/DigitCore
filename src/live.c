#include "engine.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    static Model model;
    Workspace w = {0};
    if (!model_load(&model, "model.bin") || !workspace_init(&w)) return 1;
    char line[2048];
    uint8_t x[D];

    while (fgets(line,sizeof line,stdin) && line[0]!='q') {
        size_t i=0;
        if (strspn(line,"0123456789abcdefABCDEF")!=2*D) { puts("Expected 784 bytes in hex."); continue; }
        if (strcspn(line,"\r\n")==2*D) {
            for (;i<D;i++) {
                unsigned v;
                if (sscanf(line+2*i,"%2x",&v)!=1) break;
                x[i]=(uint8_t)v;
            }
        }
        if (i!=D) { puts("Expected 784 bytes in hex."); continue; }
        if (!forward(&model,&w,x,1,FAST)) break;
        for (i=0;i<D;i+=56) {
            for (size_t j=0;j<28;j++)
                putchar(" .:-=+*#%@"[(x[i+j]+x[i+j+28])*9/510]);
            putchar('\n');
        }
        float p[C];
        memcpy(p,w.y.data,sizeof p);
        for (int j=0;j<3;j++) {
            int k=argmax(p);
            printf("Top %d: %d  %.3f%%\n",j+1,k,100.*p[k]);
            p[k]=-1;
        }

    }
    workspace_free(&w);
    return 0;
}
