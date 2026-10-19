#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
void quantize_row_q3_K_ref(const float*, void*, int64_t);
void quantize_row_q4_K_ref(const float*, void*, int64_t);
void quantize_row_q5_K_ref(const float*, void*, int64_t);
void quantize_row_q6_K_ref(const float*, void*, int64_t);
int main(int argc, char**argv){ // kqref KIND in.f32 out.bin
  FILE*f=fopen(argv[2],"rb"); fseek(f,0,SEEK_END); long n=ftell(f)/4; rewind(f);
  float*x=malloc(n*4); fread(x,4,n,f); fclose(f);
  int bs = !strcmp(argv[1],"Q3_K")?110: !strcmp(argv[1],"Q4_K")?144: !strcmp(argv[1],"Q5_K")?176:210;
  void*y=calloc(n/256,bs);
  if(!strcmp(argv[1],"Q3_K")) quantize_row_q3_K_ref(x,y,n);
  else if(!strcmp(argv[1],"Q4_K")) quantize_row_q4_K_ref(x,y,n);
  else if(!strcmp(argv[1],"Q5_K")) quantize_row_q5_K_ref(x,y,n);
  else quantize_row_q6_K_ref(x,y,n);
  FILE*o=fopen(argv[3],"wb"); fwrite(y,bs,n/256,o); fclose(o); return 0;}
