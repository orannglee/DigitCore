#include "core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t seed = 2026;
static uint32_t rng(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static float rnd(void){ return rng()/4294967296.f; }
static float jitter(void){return 2*rnd()-1;}
static void line(uint8_t *o,float x,float y,float a,float b,float w){
    float dx=a-x,dy=b-y;
    for(int j=0;j<28;j++) for(int i=0;i<28;i++){
        float t=((i-x)*dx+(j-y)*dy)/(dx*dx+dy*dy+.0001f);
        t=fminf(1,fmaxf(0,t));
        float u=i-x-dx*t,v=j-y-dy*t;
        float z=255*fminf(1,w+.5f-sqrtf(u*u+v*v));
        if(z>o[j*28+i])o[j*28+i]=(uint8_t)z;
    }
}

static void augment(uint8_t *o,const uint8_t *src,int label){
    float m=0,cx=0,cy=0;
    for(int i=0;i<D;i++){m+=src[i];cx+=src[i]*(i%28);cy+=src[i]*(i/28);}
    if(m<1){memcpy(o,src,D);return;}
    cx/=m;cy/=m;
    float dx=jitter()*1.7f,dy=jitter()*1.7f,sx=1+.18f*jitter(),sy=1+.11f*jitter(),sk=.28f*jitter();
    memset(o,0,D);
    if(label==6 && rnd()<.24f){
        float w=1.1f+.8f*rnd(),u=13.5f+dx*.6f,v=13.5f+dy*.6f;
        float rx=4.5f+1.9f*rnd(),ry=3.0f+2.2f*rnd();
        float px=u-rx,py=v+4;
        for(int k=1;k<=14;k++){
            float a=3.14159265f+6.2831853f*k/14;
            float x=u+rx*cosf(a),y=v+4+ry*sinf(a);
            line(o,px,py,x,y,w);px=x;py=y;
        }
        float end=4.9f+1.7f*rnd(),tilt=jitter()*2;
        for(int k=1;k<=10;k++){
            float a=3.14159265f+(end-3.14159265f)*k/10;
            float x=u+rx*cosf(a)+tilt*k/10,y=v-1+7*sinf(a);
            line(o,px,py,x,y,w);px=x;py=y;
        }
        return;
    }
    if((label==1||label==7)&&rnd()<.32f){
        float w=.9f+1.1f*rnd(),t=4.8f+dy,b=22.2f+dy,h=13.5f+dx;
        if(label==1){
            float a=h+2+2*jitter(),z=a+3*jitter();
            line(o,a,t,z,b,w);
            float q=.15f+.35f*rnd(),l=h-3+2*jitter(),u=t+q*(b-t);
            line(o,l,u,a+(z-a)*q,u-(rnd()*4),w);
        }else{
            float a=h+6+jitter(),z=h-4+2*jitter();
            line(o,h-6,t+jitter(),a,t,w);line(o,a,t,z,b,w);
            if(rnd()<.8f)line(o,h-5,h+jitter(),h+5,h+jitter(),w);
        }
        return;
    }
    for(int j=0;j<28;j++)for(int i=0;i<28;i++){
        float x=(i-13.5f-dx)*sx+sk*(j-13.5f)+cx,y=(j-13.5f-dy)*sy+cy;
        if(x<0||y<0||x>=27||y>=27)continue;
        int a=(int)x,b=(int)y; x-=a;y-=b;
        const uint8_t *v=src+b*28+a;
        float z=(1-y)*((1-x)*v[0]+x*v[1])+y*((1-x)*v[28]+x*v[29]);
        o[j*28+i]=(uint8_t)fminf(255,z*1.25f);
    }
}

static float step(Model *m, const uint8_t *x, int y, float rate) {
    float h[H], p[C];
    int idx[D], nz = 0;
    memcpy(h, m->b1, sizeof h);
    memcpy(p, m->b2, sizeof p);
    for (int i = 0; i < D; i++)
        if (x[i]) {
            idx[nz++] = i;
            float a = x[i] / 255.f;
            for (int k = 0; k < H; k++)
                h[k] += a * m->w1[i * H + k];
        }
    for (int k = 0; k < H; k++)
        if (h[k] > 0)
            for (int j = 0; j < C; j++)
                p[j] += h[k] * m->w2[k * C + j];
    if (!softmax(p, C))
        return NAN;
    float loss = -logf(fmaxf(p[y], 1e-30f));
    p[y] -= 1;
    for (int j = 0; j < C; j++)
        m->b2[j] -= rate * p[j];
    for (int k = 0; k < H; k++) {
        float g = 0;
        if (h[k] > 0)
            for (int j = 0; j < C; j++) {
                g += m->w2[k * C + j] * p[j];
                m->w2[k * C + j] -= rate * h[k] * p[j];
            }
        h[k] = rate * g;
        m->b1[k] -= h[k];
    }
    for (int t = 0; t < nz; t++) {
        int i = idx[t];
        float a = x[i] / 255.f;
        for (int k = 0; k < H; k++)
            m->w1[i * H + k] -= a * h[k];
    }
    return loss;
}
int main(void) {
    Dataset d = {0};
    static Model m;
    static size_t order[60000];
    if (!dataset_load(&d, "data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte") ||
        d.n != 60000) {
        dataset_free(&d);
        fprintf(stderr, "Need 60000 train samples: make data\n");
        return 1;
    }
    if(!model_load(&m,"model.bin"))return 1;
    for (size_t i = 0; i < d.n; i++)
        order[i] = i;
    for (int e = 0; e < 12; e++) {
        for (size_t i = d.n - 1; i; i--) {
            size_t j = rng() % (i + 1), t = order[i];
            order[i] = order[j];
            order[j] = t;
        }
        double loss = 0;
        float lr = .012f / (1 + .22f * e);
        for (size_t i = 0; i < d.n; i++) {
            size_t t = order[i];
            uint8_t img[D];
            augment(img,d.pixels+t*D,d.labels[t]);
            loss += step(&m, rng()%5 ? img : d.pixels+t*D, d.labels[t], lr);
        }
        printf("epoch %d lr %.5f train loss %.6f\n", e + 1, lr, loss / d.n);
        fflush(stdout);
        if (!isfinite(loss)) {
            dataset_free(&d);
            return 1;
        }
    }
    dataset_free(&d);
    return !model_save(&m, "pen.bin");
}
