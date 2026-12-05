#include "ingress/packet_validator.h"
#include <cstdio>
#include <cstdint>
static uint8_t sx3(uint16_t e){ uint8_t b0=((e>>0)^(e>>1))&1u, b1=((e>>1)^(e>>2)^(e>>4)^(e>>5))&1u, b2=((e>>3)^(e>>4)^(e>>6)^(e>>7))&1u, b3=((e>>7)^(e>>8))&1u; return b0|(b1<<1)|(b2<<2)|(b3<<3);}
int main(){ FILE*a=fopen("A_seq.bin","wb"),*b=fopen("B_zero.bin","wb"),*c=fopen("C_truth.bin","wb"); unsigned ez; uint32_t i=0; int nontriv=0;
 while(scanf("%u",&ez)==1){ uint8_t s=sx3((uint16_t)ez); nontriv+=(s!=0); uint16_t ep=(uint16_t)(i/256);
  uint64_t A=avid_pack_packet_u64(s,0,i,ep,AVID_PKT_FLAG_VALID);            // codec as written: seq in bits 32-63
  uint64_t B=avid_pack_packet_u64(s,0,0,ep,AVID_PKT_FLAG_VALID);            // same low 32 bits, upper bits zero
  uint64_t C=B | ((uint64_t)(ez&0x1FFu)<<32);                               // true Z error in bits 32-40
  fwrite(&A,8,1,a); fwrite(&B,8,1,b); fwrite(&C,8,1,c); i++; }
 fclose(a);fclose(b);fclose(c); fprintf(stderr,"packets %u nontrivial %d\n",i,nontriv); }
