#ifndef DIAGNOSTIC_WIRE_H
#define DIAGNOSTIC_WIRE_H
#include <stdint.h>
typedef struct {
 uint8_t fault,seen,n,team;uint16_t seq,age;
 uint32_t last;uint8_t raw[23];
} Receiver;
static uint16_t crc16(const uint8_t *p,unsigned n){
 uint16_t c=65535u;
 while(n--){
  c^=(uint16_t)(*p++<<8);
  for(unsigned j=0;j<8;j++)c=(uint16_t)((c<<1)^((c&32768u)?0x1021u:0u));
 }
 return c;
}
static uint16_t get16(const uint8_t *p){return (uint16_t)(p[0]|(p[1]<<8));}
static void put16(uint8_t *p,uint16_t v){p[0]=(uint8_t)v;p[1]=(uint8_t)(v>>8);}
static void watchdog(Receiver *r,uint32_t now){
 if(r->seen && (now-r->last>=160u || now-r->last+r->age>=200u)) r->fault|=1u;
}
static void receive(Receiver *r,uint8_t b,uint32_t now){
 watchdog(r,now);
 if(b=='!'){if(r->n)r->fault|=2u;r->n=1;return;}
 if(!r->n)return;
 if(r->n<=46){
  int k=b>='0'&&b<='9'?b-'0':(b>='A'&&b<='F'?b-'A'+10:-1);
  if(k<0){r->n=0;r->fault|=2u;return;}
  unsigned j=(r->n-1)/2;
  if(r->n&1)r->raw[j]=(uint8_t)(k<<4);else r->raw[j]|=(uint8_t)k;
  r->n++;return;
 }
 r->n=0;
 const uint8_t *d=r->raw,*a=d+6;
 uint8_t sum=0;
 for(unsigned i=1;i<=8;i++)sum=(uint8_t)(sum+a[i]);
 if(b!='\n'||d[0]!=2||crc16(d,21)!=((d[21]<<8)|d[22])||
    a[0]!=170||a[10]!=85||a[9]!=sum){r->fault|=2u;return;}
 uint16_t seq=get16(d+1),age=get16(d+3);
 if(r->seen && (uint16_t)(seq-r->seq)!=1)r->fault|=32u;
 if(age>=200u){r->fault|=1u;return;}
 if(a[8])r->fault|=4u;
 int x=(int16_t)get16(a+3),y=(int16_t)get16(a+5);
 uint8_t mode=a[1],cls=a[2],g=d[17],k=d[18],o=d[19],p=a[7];
 if((r->seen && r->team!=d[5]) || (d[5]!=1 && d[5]!=2) || d[20]>1 ||
    mode<1||mode>3||cls>5||x< -320||x>320||y<0||y>480||(!cls && (x||y))||
    (cls && !y)||(mode==1 && (cls>1||k||o||g>1))||(mode==2&&cls>3)||
    (mode==3&&cls&&cls!=4&&cls!=5)||a[8]>1||p!=g+k+o||p>3||(o&&p!=1)||
    (cls==4 && (o||!p))||(cls==5&&o!=1)){r->fault|=8u;return;}
 r->age=age;r->seq=seq;r->seen=1;r->team=d[5];r->last=now;
}
static unsigned emit(char *out,const uint8_t *b){
 const char *hex="0123456789ABCDEF";
 uint16_t c=crc16(b,13);
 out[0]='@';
 for(unsigned i=0;i<15;i++){
  uint8_t v=i<13?b[i]:(uint8_t)(i==13?c>>8:c);
  out[2*i+1]=hex[v>>4];out[2*i+2]=hex[v&15];
 }
 out[31]='\n';return 32;
}
#endif
