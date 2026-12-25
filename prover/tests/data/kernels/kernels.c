/* Written by tinygrad for tinystark's prover: python -m tinystark kernels.
   Not to be edited: kernels.json holds this file's hash. */

void tinystark_evaluate_layer_3_0(int* restrict data0_8, int* restrict data1_8, int* restrict data2_4) {
  int val0 = (*(data1_8+0));
  int val1 = (*(data1_8+1));
  int val2 = (*(data1_8+2));
  int val3 = (*(data1_8+3));
  int val4 = (*(data1_8+4));
  int val5 = (*(data1_8+5));
  int val6 = (*(data1_8+6));
  int val7 = (*(data1_8+7));
  int val8 = (*(data2_4+0));
  int val9 = (*(data2_4+1));
  int val10 = (*(data2_4+2));
  int val11 = (*(data2_4+3));
  long cast0 = ((long)(val0));
  long alu0 = (((long)(val1))*((long)(val8)));
  long alu1 = ((alu0&2147483647l)+(alu0>>31l));
  long alu2 = ((alu1<2147483647l)?alu1:(alu1+-2147483647l));
  long alu3 = (cast0+alu2);
  long cast1 = ((long)(val2));
  long alu4 = (((long)(val3))*((long)(val9)));
  long alu5 = ((alu4&2147483647l)+(alu4>>31l));
  long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
  long alu7 = (cast1+alu6);
  long cast2 = ((long)(val4));
  long alu8 = (((long)(val5))*((long)(val10)));
  long alu9 = ((alu8&2147483647l)+(alu8>>31l));
  long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
  long alu11 = (cast2+alu10);
  long cast3 = ((long)(val6));
  long alu12 = (((long)(val7))*((long)(val11)));
  long alu13 = ((alu12&2147483647l)+(alu12>>31l));
  long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
  long alu15 = (cast3+alu14);
  long alu16 = (cast0-alu2);
  long alu17 = (cast1-alu6);
  long alu18 = (cast2-alu10);
  long alu19 = (cast3-alu14);
  int alu20 = ((alu3<2147483647l)?((int)(alu3)):((int)((alu3+-2147483647l))));
  int alu21 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
  int alu22 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
  int alu23 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
  int alu24 = ((alu16<0l)?((int)((alu16+2147483647l))):((int)(alu16)));
  int alu25 = ((alu17<0l)?((int)((alu17+2147483647l))):((int)(alu17)));
  int alu26 = ((alu18<0l)?((int)((alu18+2147483647l))):((int)(alu18)));
  int alu27 = ((alu19<0l)?((int)((alu19+2147483647l))):((int)(alu19)));
  *(data0_8+0) = alu20;
  *(data0_8+1) = alu24;
  *(data0_8+2) = alu21;
  *(data0_8+3) = alu25;
  *(data0_8+4) = alu22;
  *(data0_8+5) = alu26;
  *(data0_8+6) = alu23;
  *(data0_8+7) = alu27;
}

void tinystark_evaluate_layer_3_1(int* restrict data0_8, int* restrict data1_8, int* restrict data2_2) {
  int val0 = (*(data1_8+0));
  int val1 = (*(data1_8+1));
  int val2 = (*(data1_8+2));
  int val3 = (*(data1_8+3));
  int val4 = (*(data1_8+4));
  int val5 = (*(data1_8+5));
  int val6 = (*(data1_8+6));
  int val7 = (*(data1_8+7));
  int val8 = (*(data2_2+0));
  int val9 = (*(data2_2+1));
  long cast0 = ((long)(val0));
  long cast1 = ((long)(val8));
  long alu0 = (((long)(val2))*cast1);
  long alu1 = ((alu0&2147483647l)+(alu0>>31l));
  long alu2 = ((alu1<2147483647l)?alu1:(alu1+-2147483647l));
  long alu3 = (cast0+alu2);
  long cast2 = ((long)(val1));
  long alu4 = (((long)(val3))*cast1);
  long alu5 = ((alu4&2147483647l)+(alu4>>31l));
  long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
  long alu7 = (cast2+alu6);
  long cast3 = ((long)(val4));
  long cast4 = ((long)(val9));
  long alu8 = (((long)(val6))*cast4);
  long alu9 = ((alu8&2147483647l)+(alu8>>31l));
  long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
  long alu11 = (cast3+alu10);
  long cast5 = ((long)(val5));
  long alu12 = (((long)(val7))*cast4);
  long alu13 = ((alu12&2147483647l)+(alu12>>31l));
  long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
  long alu15 = (cast5+alu14);
  long alu16 = (cast0-alu2);
  long alu17 = (cast2-alu6);
  long alu18 = (cast3-alu10);
  long alu19 = (cast5-alu14);
  int alu20 = ((alu3<2147483647l)?((int)(alu3)):((int)((alu3+-2147483647l))));
  int alu21 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
  int alu22 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
  int alu23 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
  int alu24 = ((alu16<0l)?((int)((alu16+2147483647l))):((int)(alu16)));
  int alu25 = ((alu17<0l)?((int)((alu17+2147483647l))):((int)(alu17)));
  int alu26 = ((alu18<0l)?((int)((alu18+2147483647l))):((int)(alu18)));
  int alu27 = ((alu19<0l)?((int)((alu19+2147483647l))):((int)(alu19)));
  *(data0_8+0) = alu20;
  *(data0_8+1) = alu21;
  *(data0_8+2) = alu24;
  *(data0_8+3) = alu25;
  *(data0_8+4) = alu22;
  *(data0_8+5) = alu23;
  *(data0_8+6) = alu26;
  *(data0_8+7) = alu27;
}

void tinystark_evaluate_layer_3_2(int* restrict data0_8, int* restrict data1_8, int* restrict data2_1) {
  int val0 = (*(data1_8+0));
  int val1 = (*(data1_8+1));
  int val2 = (*(data1_8+2));
  int val3 = (*(data1_8+3));
  int val4 = (*(data1_8+4));
  int val5 = (*(data1_8+5));
  int val6 = (*(data1_8+6));
  int val7 = (*(data1_8+7));
  int val8 = (*(data2_1+0));
  long cast0 = ((long)(val0));
  long cast1 = ((long)(val8));
  long alu0 = (((long)(val4))*cast1);
  long alu1 = ((alu0&2147483647l)+(alu0>>31l));
  long alu2 = ((alu1<2147483647l)?alu1:(alu1+-2147483647l));
  long alu3 = (cast0+alu2);
  long cast2 = ((long)(val1));
  long alu4 = (((long)(val5))*cast1);
  long alu5 = ((alu4&2147483647l)+(alu4>>31l));
  long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
  long alu7 = (cast2+alu6);
  long cast3 = ((long)(val2));
  long alu8 = (((long)(val6))*cast1);
  long alu9 = ((alu8&2147483647l)+(alu8>>31l));
  long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
  long alu11 = (cast3+alu10);
  long cast4 = ((long)(val3));
  long alu12 = (((long)(val7))*cast1);
  long alu13 = ((alu12&2147483647l)+(alu12>>31l));
  long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
  long alu15 = (cast4+alu14);
  long alu16 = (cast0-alu2);
  long alu17 = (cast2-alu6);
  long alu18 = (cast3-alu10);
  long alu19 = (cast4-alu14);
  int alu20 = ((alu3<2147483647l)?((int)(alu3)):((int)((alu3+-2147483647l))));
  int alu21 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
  int alu22 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
  int alu23 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
  int alu24 = ((alu16<0l)?((int)((alu16+2147483647l))):((int)(alu16)));
  int alu25 = ((alu17<0l)?((int)((alu17+2147483647l))):((int)(alu17)));
  int alu26 = ((alu18<0l)?((int)((alu18+2147483647l))):((int)(alu18)));
  int alu27 = ((alu19<0l)?((int)((alu19+2147483647l))):((int)(alu19)));
  *(data0_8+0) = alu20;
  *(data0_8+1) = alu21;
  *(data0_8+2) = alu22;
  *(data0_8+3) = alu23;
  *(data0_8+4) = alu24;
  *(data0_8+5) = alu25;
  *(data0_8+6) = alu26;
  *(data0_8+7) = alu27;
}

void tinystark_evaluate_layer_5_0(int* restrict data0_32, int* restrict data1_32, int* restrict data2_16) {
  for (int Lidx0_0 = 0; Lidx0_0 < 16; Lidx0_0++) {
    int alu0 = (Lidx0_0<<1);
    int alu1 = (alu0+1);
    int val0 = (*(data1_32+alu1));
    int val1 = (*(data1_32+alu0));
    int val2 = (*(data2_16+Lidx0_0));
    long cast0 = ((long)(val1));
    long alu2 = (((long)(val0))*((long)(val2)));
    long alu3 = ((alu2&2147483647l)+(alu2>>31l));
    long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
    long alu5 = (cast0+alu4);
    long alu6 = (cast0-alu4);
    int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
    int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
    *(data0_32+alu1) = alu8;
    *(data0_32+alu0) = alu7;
  }
}

void tinystark_evaluate_layer_5_1(int* restrict data0_32, int* restrict data1_32, int* restrict data2_8) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 8; Lidx0_0_0++) {
    int alu0 = (Lidx0_0_0<<2);
    int alu1 = (alu0+1);
    int val0 = (*(data1_32+alu1));
    int alu2 = (alu0+2);
    int val1 = (*(data1_32+alu2));
    int alu3 = (alu0+3);
    int val2 = (*(data1_32+alu3));
    int val3 = (*(data1_32+alu0));
    int val4 = (*(data2_8+Lidx0_0_0));
    long cast0 = ((long)(val0));
    long cast1 = ((long)(val4));
    long alu4 = (((long)(val2))*cast1);
    long alu5 = ((alu4&2147483647l)+(alu4>>31l));
    long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
    long alu7 = (cast0+alu6);
    long cast2 = ((long)(val3));
    long alu8 = (((long)(val1))*cast1);
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast2+alu10);
    long alu12 = (cast0-alu6);
    long alu13 = (cast2-alu10);
    int alu14 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
    int alu15 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    int alu17 = ((alu13<0l)?((int)((alu13+2147483647l))):((int)(alu13)));
    *(data0_32+alu1) = alu14;
    *(data0_32+alu2) = alu17;
    *(data0_32+alu3) = alu16;
    *(data0_32+alu0) = alu15;
  }
}

void tinystark_evaluate_layer_5_2(int* restrict data0_32, int* restrict data1_32, int* restrict data2_4) {
  int val0 = (*(data1_32+0));
  int val1 = (*(data1_32+1));
  int val2 = (*(data1_32+2));
  int val3 = (*(data1_32+3));
  int val4 = (*(data1_32+4));
  int val5 = (*(data1_32+5));
  int val6 = (*(data1_32+6));
  int val7 = (*(data1_32+7));
  int val8 = (*(data1_32+8));
  int val9 = (*(data1_32+9));
  int val10 = (*(data1_32+10));
  int val11 = (*(data1_32+11));
  int val12 = (*(data1_32+12));
  int val13 = (*(data1_32+13));
  int val14 = (*(data1_32+14));
  int val15 = (*(data1_32+15));
  int val16 = (*(data1_32+16));
  int val17 = (*(data1_32+17));
  int val18 = (*(data1_32+18));
  int val19 = (*(data1_32+19));
  int val20 = (*(data1_32+20));
  int val21 = (*(data1_32+21));
  int val22 = (*(data1_32+22));
  int val23 = (*(data1_32+23));
  int val24 = (*(data1_32+24));
  int val25 = (*(data1_32+25));
  int val26 = (*(data1_32+26));
  int val27 = (*(data1_32+27));
  int val28 = (*(data1_32+28));
  int val29 = (*(data1_32+29));
  int val30 = (*(data1_32+30));
  int val31 = (*(data1_32+31));
  int val32 = (*(data2_4+0));
  int val33 = (*(data2_4+1));
  int val34 = (*(data2_4+2));
  int val35 = (*(data2_4+3));
  long cast0 = ((long)(val0));
  long cast1 = ((long)(val32));
  long alu0 = (((long)(val4))*cast1);
  long alu1 = ((alu0&2147483647l)+(alu0>>31l));
  long alu2 = ((alu1<2147483647l)?alu1:(alu1+-2147483647l));
  long alu3 = (cast0+alu2);
  long cast2 = ((long)(val1));
  long alu4 = (((long)(val5))*cast1);
  long alu5 = ((alu4&2147483647l)+(alu4>>31l));
  long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
  long alu7 = (cast2+alu6);
  long cast3 = ((long)(val2));
  long alu8 = (((long)(val6))*cast1);
  long alu9 = ((alu8&2147483647l)+(alu8>>31l));
  long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
  long alu11 = (cast3+alu10);
  long cast4 = ((long)(val3));
  long alu12 = (((long)(val7))*cast1);
  long alu13 = ((alu12&2147483647l)+(alu12>>31l));
  long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
  long alu15 = (cast4+alu14);
  long cast5 = ((long)(val8));
  long cast6 = ((long)(val33));
  long alu16 = (((long)(val12))*cast6);
  long alu17 = ((alu16&2147483647l)+(alu16>>31l));
  long alu18 = ((alu17<2147483647l)?alu17:(alu17+-2147483647l));
  long alu19 = (cast5+alu18);
  long cast7 = ((long)(val9));
  long alu20 = (((long)(val13))*cast6);
  long alu21 = ((alu20&2147483647l)+(alu20>>31l));
  long alu22 = ((alu21<2147483647l)?alu21:(alu21+-2147483647l));
  long alu23 = (cast7+alu22);
  long cast8 = ((long)(val10));
  long alu24 = (((long)(val14))*cast6);
  long alu25 = ((alu24&2147483647l)+(alu24>>31l));
  long alu26 = ((alu25<2147483647l)?alu25:(alu25+-2147483647l));
  long alu27 = (cast8+alu26);
  long cast9 = ((long)(val11));
  long alu28 = (((long)(val15))*cast6);
  long alu29 = ((alu28&2147483647l)+(alu28>>31l));
  long alu30 = ((alu29<2147483647l)?alu29:(alu29+-2147483647l));
  long alu31 = (cast9+alu30);
  long cast10 = ((long)(val16));
  long cast11 = ((long)(val34));
  long alu32 = (((long)(val20))*cast11);
  long alu33 = ((alu32&2147483647l)+(alu32>>31l));
  long alu34 = ((alu33<2147483647l)?alu33:(alu33+-2147483647l));
  long alu35 = (cast10+alu34);
  long cast12 = ((long)(val17));
  long alu36 = (((long)(val21))*cast11);
  long alu37 = ((alu36&2147483647l)+(alu36>>31l));
  long alu38 = ((alu37<2147483647l)?alu37:(alu37+-2147483647l));
  long alu39 = (cast12+alu38);
  long cast13 = ((long)(val18));
  long alu40 = (((long)(val22))*cast11);
  long alu41 = ((alu40&2147483647l)+(alu40>>31l));
  long alu42 = ((alu41<2147483647l)?alu41:(alu41+-2147483647l));
  long alu43 = (cast13+alu42);
  long cast14 = ((long)(val19));
  long alu44 = (((long)(val23))*cast11);
  long alu45 = ((alu44&2147483647l)+(alu44>>31l));
  long alu46 = ((alu45<2147483647l)?alu45:(alu45+-2147483647l));
  long alu47 = (cast14+alu46);
  long cast15 = ((long)(val24));
  long cast16 = ((long)(val35));
  long alu48 = (((long)(val28))*cast16);
  long alu49 = ((alu48&2147483647l)+(alu48>>31l));
  long alu50 = ((alu49<2147483647l)?alu49:(alu49+-2147483647l));
  long alu51 = (cast15+alu50);
  long cast17 = ((long)(val25));
  long alu52 = (((long)(val29))*cast16);
  long alu53 = ((alu52&2147483647l)+(alu52>>31l));
  long alu54 = ((alu53<2147483647l)?alu53:(alu53+-2147483647l));
  long alu55 = (cast17+alu54);
  long cast18 = ((long)(val26));
  long alu56 = (((long)(val30))*cast16);
  long alu57 = ((alu56&2147483647l)+(alu56>>31l));
  long alu58 = ((alu57<2147483647l)?alu57:(alu57+-2147483647l));
  long alu59 = (cast18+alu58);
  long cast19 = ((long)(val27));
  long alu60 = (((long)(val31))*cast16);
  long alu61 = ((alu60&2147483647l)+(alu60>>31l));
  long alu62 = ((alu61<2147483647l)?alu61:(alu61+-2147483647l));
  long alu63 = (cast19+alu62);
  long alu64 = (cast0-alu2);
  long alu65 = (cast2-alu6);
  long alu66 = (cast3-alu10);
  long alu67 = (cast4-alu14);
  long alu68 = (cast5-alu18);
  long alu69 = (cast7-alu22);
  long alu70 = (cast8-alu26);
  long alu71 = (cast9-alu30);
  long alu72 = (cast10-alu34);
  long alu73 = (cast12-alu38);
  long alu74 = (cast13-alu42);
  long alu75 = (cast14-alu46);
  long alu76 = (cast15-alu50);
  long alu77 = (cast17-alu54);
  long alu78 = (cast18-alu58);
  long alu79 = (cast19-alu62);
  int alu80 = ((alu3<2147483647l)?((int)(alu3)):((int)((alu3+-2147483647l))));
  int alu81 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
  int alu82 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
  int alu83 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
  int alu84 = ((alu19<2147483647l)?((int)(alu19)):((int)((alu19+-2147483647l))));
  int alu85 = ((alu23<2147483647l)?((int)(alu23)):((int)((alu23+-2147483647l))));
  int alu86 = ((alu27<2147483647l)?((int)(alu27)):((int)((alu27+-2147483647l))));
  int alu87 = ((alu31<2147483647l)?((int)(alu31)):((int)((alu31+-2147483647l))));
  int alu88 = ((alu35<2147483647l)?((int)(alu35)):((int)((alu35+-2147483647l))));
  int alu89 = ((alu39<2147483647l)?((int)(alu39)):((int)((alu39+-2147483647l))));
  int alu90 = ((alu43<2147483647l)?((int)(alu43)):((int)((alu43+-2147483647l))));
  int alu91 = ((alu47<2147483647l)?((int)(alu47)):((int)((alu47+-2147483647l))));
  int alu92 = ((alu51<2147483647l)?((int)(alu51)):((int)((alu51+-2147483647l))));
  int alu93 = ((alu55<2147483647l)?((int)(alu55)):((int)((alu55+-2147483647l))));
  int alu94 = ((alu59<2147483647l)?((int)(alu59)):((int)((alu59+-2147483647l))));
  int alu95 = ((alu63<2147483647l)?((int)(alu63)):((int)((alu63+-2147483647l))));
  int alu96 = ((alu64<0l)?((int)((alu64+2147483647l))):((int)(alu64)));
  int alu97 = ((alu65<0l)?((int)((alu65+2147483647l))):((int)(alu65)));
  int alu98 = ((alu66<0l)?((int)((alu66+2147483647l))):((int)(alu66)));
  int alu99 = ((alu67<0l)?((int)((alu67+2147483647l))):((int)(alu67)));
  int alu100 = ((alu68<0l)?((int)((alu68+2147483647l))):((int)(alu68)));
  int alu101 = ((alu69<0l)?((int)((alu69+2147483647l))):((int)(alu69)));
  int alu102 = ((alu70<0l)?((int)((alu70+2147483647l))):((int)(alu70)));
  int alu103 = ((alu71<0l)?((int)((alu71+2147483647l))):((int)(alu71)));
  int alu104 = ((alu72<0l)?((int)((alu72+2147483647l))):((int)(alu72)));
  int alu105 = ((alu73<0l)?((int)((alu73+2147483647l))):((int)(alu73)));
  int alu106 = ((alu74<0l)?((int)((alu74+2147483647l))):((int)(alu74)));
  int alu107 = ((alu75<0l)?((int)((alu75+2147483647l))):((int)(alu75)));
  int alu108 = ((alu76<0l)?((int)((alu76+2147483647l))):((int)(alu76)));
  int alu109 = ((alu77<0l)?((int)((alu77+2147483647l))):((int)(alu77)));
  int alu110 = ((alu78<0l)?((int)((alu78+2147483647l))):((int)(alu78)));
  int alu111 = ((alu79<0l)?((int)((alu79+2147483647l))):((int)(alu79)));
  *(data0_32+0) = alu80;
  *(data0_32+1) = alu81;
  *(data0_32+2) = alu82;
  *(data0_32+3) = alu83;
  *(data0_32+4) = alu96;
  *(data0_32+5) = alu97;
  *(data0_32+6) = alu98;
  *(data0_32+7) = alu99;
  *(data0_32+8) = alu84;
  *(data0_32+9) = alu85;
  *(data0_32+10) = alu86;
  *(data0_32+11) = alu87;
  *(data0_32+12) = alu100;
  *(data0_32+13) = alu101;
  *(data0_32+14) = alu102;
  *(data0_32+15) = alu103;
  *(data0_32+16) = alu88;
  *(data0_32+17) = alu89;
  *(data0_32+18) = alu90;
  *(data0_32+19) = alu91;
  *(data0_32+20) = alu104;
  *(data0_32+21) = alu105;
  *(data0_32+22) = alu106;
  *(data0_32+23) = alu107;
  *(data0_32+24) = alu92;
  *(data0_32+25) = alu93;
  *(data0_32+26) = alu94;
  *(data0_32+27) = alu95;
  *(data0_32+28) = alu108;
  *(data0_32+29) = alu109;
  *(data0_32+30) = alu110;
  *(data0_32+31) = alu111;
}

void tinystark_evaluate_layer_5_3(int* restrict data0_32, int* restrict data1_32, int* restrict data2_2) {
  int val0 = (*(data2_2+0));
  int val1 = (*(data2_2+1));
  for (int Lidx0_1 = 0; Lidx0_1 < 8; Lidx0_1++) {
    int alu0 = (Lidx0_1+8);
    int val2 = (*(data1_32+alu0));
    int alu1 = (Lidx0_1+16);
    int val3 = (*(data1_32+alu1));
    int alu2 = (Lidx0_1+24);
    int val4 = (*(data1_32+alu2));
    int val5 = (*(data1_32+Lidx0_1));
    long cast0 = ((long)(val3));
    long alu3 = (((long)(val4))*((long)(val1)));
    long alu4 = ((alu3&2147483647l)+(alu3>>31l));
    long alu5 = ((alu4<2147483647l)?alu4:(alu4+-2147483647l));
    long alu6 = (cast0+alu5);
    long cast1 = ((long)(val5));
    long alu7 = (((long)(val2))*((long)(val0)));
    long alu8 = ((alu7&2147483647l)+(alu7>>31l));
    long alu9 = ((alu8<2147483647l)?alu8:(alu8+-2147483647l));
    long alu10 = (cast1+alu9);
    long alu11 = (cast0-alu5);
    long alu12 = (cast1-alu9);
    int alu13 = ((alu6<2147483647l)?((int)(alu6)):((int)((alu6+-2147483647l))));
    int alu14 = ((alu10<2147483647l)?((int)(alu10)):((int)((alu10+-2147483647l))));
    int alu15 = ((alu11<0l)?((int)((alu11+2147483647l))):((int)(alu11)));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    *(data0_32+alu0) = alu16;
    *(data0_32+alu1) = alu13;
    *(data0_32+alu2) = alu15;
    *(data0_32+Lidx0_1) = alu14;
  }
}

void tinystark_evaluate_layer_5_4(int* restrict data0_32, int* restrict data1_32, int* restrict data2_1) {
  int val0 = (*(data2_1+0));
  for (int Lidx0_1 = 0; Lidx0_1 < 16; Lidx0_1++) {
    int alu0 = (Lidx0_1+16);
    int val1 = (*(data1_32+alu0));
    int val2 = (*(data1_32+Lidx0_1));
    long cast0 = ((long)(val2));
    long alu1 = (((long)(val1))*((long)(val0)));
    long alu2 = ((alu1&2147483647l)+(alu1>>31l));
    long alu3 = ((alu2<2147483647l)?alu2:(alu2+-2147483647l));
    long alu4 = (cast0+alu3);
    long alu5 = (cast0-alu3);
    int alu6 = ((alu4<2147483647l)?((int)(alu4)):((int)((alu4+-2147483647l))));
    int alu7 = ((alu5<0l)?((int)((alu5+2147483647l))):((int)(alu5)));
    *(data0_32+alu0) = alu7;
    *(data0_32+Lidx0_1) = alu6;
  }
}

void tinystark_evaluate_layer_10_0(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_512) {
  for (int Lidx0_0 = 0; Lidx0_0 < 512; Lidx0_0++) {
    int alu0 = (Lidx0_0<<1);
    int alu1 = (alu0+1);
    int val0 = (*(data1_1024+alu1));
    int val1 = (*(data1_1024+alu0));
    int val2 = (*(data2_512+Lidx0_0));
    long cast0 = ((long)(val1));
    long alu2 = (((long)(val0))*((long)(val2)));
    long alu3 = ((alu2&2147483647l)+(alu2>>31l));
    long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
    long alu5 = (cast0+alu4);
    long alu6 = (cast0-alu4);
    int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
    int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
    *(data0_1024+alu1) = alu8;
    *(data0_1024+alu0) = alu7;
  }
}

void tinystark_evaluate_layer_10_1(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_256) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 256; Lidx0_0_0++) {
    int alu0 = (Lidx0_0_0<<2);
    int alu1 = (alu0+1);
    int val0 = (*(data1_1024+alu1));
    int alu2 = (alu0+2);
    int val1 = (*(data1_1024+alu2));
    int alu3 = (alu0+3);
    int val2 = (*(data1_1024+alu3));
    int val3 = (*(data1_1024+alu0));
    int val4 = (*(data2_256+Lidx0_0_0));
    long cast0 = ((long)(val0));
    long cast1 = ((long)(val4));
    long alu4 = (((long)(val2))*cast1);
    long alu5 = ((alu4&2147483647l)+(alu4>>31l));
    long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
    long alu7 = (cast0+alu6);
    long cast2 = ((long)(val3));
    long alu8 = (((long)(val1))*cast1);
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast2+alu10);
    long alu12 = (cast0-alu6);
    long alu13 = (cast2-alu10);
    int alu14 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
    int alu15 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    int alu17 = ((alu13<0l)?((int)((alu13+2147483647l))):((int)(alu13)));
    *(data0_1024+alu1) = alu14;
    *(data0_1024+alu2) = alu17;
    *(data0_1024+alu3) = alu16;
    *(data0_1024+alu0) = alu15;
  }
}

void tinystark_evaluate_layer_10_2(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_128) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 128; Lidx0_0_0++) {
    int alu0 = (Lidx0_0_0<<3);
    int alu1 = (alu0+1);
    int val0 = (*(data1_1024+alu1));
    int alu2 = (alu0+2);
    int val1 = (*(data1_1024+alu2));
    int alu3 = (alu0+3);
    int val2 = (*(data1_1024+alu3));
    int alu4 = (alu0+4);
    int val3 = (*(data1_1024+alu4));
    int alu5 = (alu0+5);
    int val4 = (*(data1_1024+alu5));
    int alu6 = (alu0+6);
    int val5 = (*(data1_1024+alu6));
    int alu7 = (alu0+7);
    int val6 = (*(data1_1024+alu7));
    int val7 = (*(data1_1024+alu0));
    int val8 = (*(data2_128+Lidx0_0_0));
    long cast0 = ((long)(val0));
    long cast1 = ((long)(val8));
    long alu8 = (((long)(val4))*cast1);
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast0+alu10);
    long cast2 = ((long)(val1));
    long alu12 = (((long)(val5))*cast1);
    long alu13 = ((alu12&2147483647l)+(alu12>>31l));
    long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
    long alu15 = (cast2+alu14);
    long cast3 = ((long)(val2));
    long alu16 = (((long)(val6))*cast1);
    long alu17 = ((alu16&2147483647l)+(alu16>>31l));
    long alu18 = ((alu17<2147483647l)?alu17:(alu17+-2147483647l));
    long alu19 = (cast3+alu18);
    long cast4 = ((long)(val7));
    long alu20 = (((long)(val3))*cast1);
    long alu21 = ((alu20&2147483647l)+(alu20>>31l));
    long alu22 = ((alu21<2147483647l)?alu21:(alu21+-2147483647l));
    long alu23 = (cast4+alu22);
    long alu24 = (cast0-alu10);
    long alu25 = (cast2-alu14);
    long alu26 = (cast3-alu18);
    long alu27 = (cast4-alu22);
    int alu28 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu29 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
    int alu30 = ((alu19<2147483647l)?((int)(alu19)):((int)((alu19+-2147483647l))));
    int alu31 = ((alu23<2147483647l)?((int)(alu23)):((int)((alu23+-2147483647l))));
    int alu32 = ((alu24<0l)?((int)((alu24+2147483647l))):((int)(alu24)));
    int alu33 = ((alu25<0l)?((int)((alu25+2147483647l))):((int)(alu25)));
    int alu34 = ((alu26<0l)?((int)((alu26+2147483647l))):((int)(alu26)));
    int alu35 = ((alu27<0l)?((int)((alu27+2147483647l))):((int)(alu27)));
    *(data0_1024+alu1) = alu28;
    *(data0_1024+alu2) = alu29;
    *(data0_1024+alu3) = alu30;
    *(data0_1024+alu4) = alu35;
    *(data0_1024+alu5) = alu32;
    *(data0_1024+alu6) = alu33;
    *(data0_1024+alu7) = alu34;
    *(data0_1024+alu0) = alu31;
  }
}

void tinystark_evaluate_layer_10_3(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_64) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 64; Lidx0_0_0++) {
    int val0 = (*(data2_64+Lidx0_0_0));
    for (int Lidx0_1 = 0; Lidx0_1 < 8; Lidx0_1++) {
      int alu0 = ((Lidx0_0_0<<4)+Lidx0_1);
      int alu1 = (alu0+8);
      int val1 = (*(data1_1024+alu1));
      int val2 = (*(data1_1024+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_1024+alu1) = alu8;
      *(data0_1024+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_10_4(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_32) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 32; Lidx0_0_0++) {
    int val0 = (*(data2_32+Lidx0_0_0));
    for (int Lidx0_1 = 0; Lidx0_1 < 16; Lidx0_1++) {
      int alu0 = ((Lidx0_0_0<<5)+Lidx0_1);
      int alu1 = (alu0+16);
      int val1 = (*(data1_1024+alu1));
      int val2 = (*(data1_1024+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_1024+alu1) = alu8;
      *(data0_1024+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_10_5(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_16) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 16; Lidx0_0_0++) {
    int val0 = (*(data2_16+Lidx0_0_0));
    for (int Lidx0_1 = 0; Lidx0_1 < 32; Lidx0_1++) {
      int alu0 = ((Lidx0_0_0<<6)+Lidx0_1);
      int alu1 = (alu0+32);
      int val1 = (*(data1_1024+alu1));
      int val2 = (*(data1_1024+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_1024+alu1) = alu8;
      *(data0_1024+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_10_6(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_8) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 8; Lidx0_0_0++) {
    int val0 = (*(data2_8+Lidx0_0_0));
    for (int Lidx0_1 = 0; Lidx0_1 < 64; Lidx0_1++) {
      int alu0 = ((Lidx0_0_0<<7)+Lidx0_1);
      int alu1 = (alu0+64);
      int val1 = (*(data1_1024+alu1));
      int val2 = (*(data1_1024+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_1024+alu1) = alu8;
      *(data0_1024+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_10_7(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_4) {
  int val0 = (*(data2_4+0));
  int val1 = (*(data2_4+1));
  int val2 = (*(data2_4+2));
  int val3 = (*(data2_4+3));
  for (int Lidx0_1 = 0; Lidx0_1 < 128; Lidx0_1++) {
    int alu0 = (Lidx0_1+128);
    int val4 = (*(data1_1024+alu0));
    int alu1 = (Lidx0_1+256);
    int val5 = (*(data1_1024+alu1));
    int alu2 = (Lidx0_1+384);
    int val6 = (*(data1_1024+alu2));
    int alu3 = (Lidx0_1+512);
    int val7 = (*(data1_1024+alu3));
    int alu4 = (Lidx0_1+640);
    int val8 = (*(data1_1024+alu4));
    int alu5 = (Lidx0_1+768);
    int val9 = (*(data1_1024+alu5));
    int alu6 = (Lidx0_1+896);
    int val10 = (*(data1_1024+alu6));
    int val11 = (*(data1_1024+Lidx0_1));
    long cast0 = ((long)(val5));
    long alu7 = (((long)(val6))*((long)(val1)));
    long alu8 = ((alu7&2147483647l)+(alu7>>31l));
    long alu9 = ((alu8<2147483647l)?alu8:(alu8+-2147483647l));
    long alu10 = (cast0+alu9);
    long cast1 = ((long)(val7));
    long alu11 = (((long)(val8))*((long)(val2)));
    long alu12 = ((alu11&2147483647l)+(alu11>>31l));
    long alu13 = ((alu12<2147483647l)?alu12:(alu12+-2147483647l));
    long alu14 = (cast1+alu13);
    long cast2 = ((long)(val9));
    long alu15 = (((long)(val10))*((long)(val3)));
    long alu16 = ((alu15&2147483647l)+(alu15>>31l));
    long alu17 = ((alu16<2147483647l)?alu16:(alu16+-2147483647l));
    long alu18 = (cast2+alu17);
    long cast3 = ((long)(val11));
    long alu19 = (((long)(val4))*((long)(val0)));
    long alu20 = ((alu19&2147483647l)+(alu19>>31l));
    long alu21 = ((alu20<2147483647l)?alu20:(alu20+-2147483647l));
    long alu22 = (cast3+alu21);
    long alu23 = (cast0-alu9);
    long alu24 = (cast1-alu13);
    long alu25 = (cast2-alu17);
    long alu26 = (cast3-alu21);
    int alu27 = ((alu10<2147483647l)?((int)(alu10)):((int)((alu10+-2147483647l))));
    int alu28 = ((alu14<2147483647l)?((int)(alu14)):((int)((alu14+-2147483647l))));
    int alu29 = ((alu18<2147483647l)?((int)(alu18)):((int)((alu18+-2147483647l))));
    int alu30 = ((alu22<2147483647l)?((int)(alu22)):((int)((alu22+-2147483647l))));
    int alu31 = ((alu23<0l)?((int)((alu23+2147483647l))):((int)(alu23)));
    int alu32 = ((alu24<0l)?((int)((alu24+2147483647l))):((int)(alu24)));
    int alu33 = ((alu25<0l)?((int)((alu25+2147483647l))):((int)(alu25)));
    int alu34 = ((alu26<0l)?((int)((alu26+2147483647l))):((int)(alu26)));
    *(data0_1024+alu0) = alu34;
    *(data0_1024+alu1) = alu27;
    *(data0_1024+alu2) = alu31;
    *(data0_1024+alu3) = alu28;
    *(data0_1024+alu4) = alu32;
    *(data0_1024+alu5) = alu29;
    *(data0_1024+alu6) = alu33;
    *(data0_1024+Lidx0_1) = alu30;
  }
}

void tinystark_evaluate_layer_10_8(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_2) {
  int val0 = (*(data2_2+0));
  int val1 = (*(data2_2+1));
  for (int Lidx0_1 = 0; Lidx0_1 < 256; Lidx0_1++) {
    int alu0 = (Lidx0_1+256);
    int val2 = (*(data1_1024+alu0));
    int alu1 = (Lidx0_1+512);
    int val3 = (*(data1_1024+alu1));
    int alu2 = (Lidx0_1+768);
    int val4 = (*(data1_1024+alu2));
    int val5 = (*(data1_1024+Lidx0_1));
    long cast0 = ((long)(val3));
    long alu3 = (((long)(val4))*((long)(val1)));
    long alu4 = ((alu3&2147483647l)+(alu3>>31l));
    long alu5 = ((alu4<2147483647l)?alu4:(alu4+-2147483647l));
    long alu6 = (cast0+alu5);
    long cast1 = ((long)(val5));
    long alu7 = (((long)(val2))*((long)(val0)));
    long alu8 = ((alu7&2147483647l)+(alu7>>31l));
    long alu9 = ((alu8<2147483647l)?alu8:(alu8+-2147483647l));
    long alu10 = (cast1+alu9);
    long alu11 = (cast0-alu5);
    long alu12 = (cast1-alu9);
    int alu13 = ((alu6<2147483647l)?((int)(alu6)):((int)((alu6+-2147483647l))));
    int alu14 = ((alu10<2147483647l)?((int)(alu10)):((int)((alu10+-2147483647l))));
    int alu15 = ((alu11<0l)?((int)((alu11+2147483647l))):((int)(alu11)));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    *(data0_1024+alu0) = alu16;
    *(data0_1024+alu1) = alu13;
    *(data0_1024+alu2) = alu15;
    *(data0_1024+Lidx0_1) = alu14;
  }
}

void tinystark_evaluate_layer_10_9(int* restrict data0_1024, int* restrict data1_1024, int* restrict data2_1) {
  int val0 = (*(data2_1+0));
  for (int Lidx0_1 = 0; Lidx0_1 < 512; Lidx0_1++) {
    int alu0 = (Lidx0_1+512);
    int val1 = (*(data1_1024+alu0));
    int val2 = (*(data1_1024+Lidx0_1));
    long cast0 = ((long)(val2));
    long alu1 = (((long)(val1))*((long)(val0)));
    long alu2 = ((alu1&2147483647l)+(alu1>>31l));
    long alu3 = ((alu2<2147483647l)?alu2:(alu2+-2147483647l));
    long alu4 = (cast0+alu3);
    long alu5 = (cast0-alu3);
    int alu6 = ((alu4<2147483647l)?((int)(alu4)):((int)((alu4+-2147483647l))));
    int alu7 = ((alu5<0l)?((int)((alu5+2147483647l))):((int)(alu5)));
    *(data0_1024+alu0) = alu7;
    *(data0_1024+Lidx0_1) = alu6;
  }
}

void tinystark_evaluate_layer_18_0(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_131072, const int data3_) {
  for (int Lidx0_0 = 0; Lidx0_0 < 65536; Lidx0_0++) {
    int alu0 = ((data3_<<17)+(Lidx0_0<<1));
    int alu1 = (alu0+1);
    int val0 = (*(data1_262144+alu1));
    int val1 = (*(data1_262144+alu0));
    int val2 = (*(data2_131072+((data3_<<16)+Lidx0_0)));
    long cast0 = ((long)(val1));
    long alu2 = (((long)(val0))*((long)(val2)));
    long alu3 = ((alu2&2147483647l)+(alu2>>31l));
    long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
    long alu5 = (cast0+alu4);
    long alu6 = (cast0-alu4);
    int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
    int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
    *(data0_262144+alu1) = alu8;
    *(data0_262144+alu0) = alu7;
  }
}

void tinystark_evaluate_layer_18_1(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_65536, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 32768; Lidx0_0_0++) {
    int alu0 = ((data3_<<17)+(Lidx0_0_0<<2));
    int alu1 = (alu0+1);
    int val0 = (*(data1_262144+alu1));
    int alu2 = (alu0+2);
    int val1 = (*(data1_262144+alu2));
    int alu3 = (alu0+3);
    int val2 = (*(data1_262144+alu3));
    int val3 = (*(data1_262144+alu0));
    int val4 = (*(data2_65536+((data3_<<15)+Lidx0_0_0)));
    long cast0 = ((long)(val0));
    long cast1 = ((long)(val4));
    long alu4 = (((long)(val2))*cast1);
    long alu5 = ((alu4&2147483647l)+(alu4>>31l));
    long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
    long alu7 = (cast0+alu6);
    long cast2 = ((long)(val3));
    long alu8 = (((long)(val1))*cast1);
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast2+alu10);
    long alu12 = (cast0-alu6);
    long alu13 = (cast2-alu10);
    int alu14 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
    int alu15 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    int alu17 = ((alu13<0l)?((int)((alu13+2147483647l))):((int)(alu13)));
    *(data0_262144+alu1) = alu14;
    *(data0_262144+alu2) = alu17;
    *(data0_262144+alu3) = alu16;
    *(data0_262144+alu0) = alu15;
  }
}

void tinystark_evaluate_layer_18_2(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_32768, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 16384; Lidx0_0_0++) {
    int alu0 = ((data3_<<17)+(Lidx0_0_0<<3));
    int alu1 = (alu0+1);
    int val0 = (*(data1_262144+alu1));
    int alu2 = (alu0+2);
    int val1 = (*(data1_262144+alu2));
    int alu3 = (alu0+3);
    int val2 = (*(data1_262144+alu3));
    int alu4 = (alu0+4);
    int val3 = (*(data1_262144+alu4));
    int alu5 = (alu0+5);
    int val4 = (*(data1_262144+alu5));
    int alu6 = (alu0+6);
    int val5 = (*(data1_262144+alu6));
    int alu7 = (alu0+7);
    int val6 = (*(data1_262144+alu7));
    int val7 = (*(data1_262144+alu0));
    int val8 = (*(data2_32768+((data3_<<14)+Lidx0_0_0)));
    long cast0 = ((long)(val0));
    long cast1 = ((long)(val8));
    long alu8 = (((long)(val4))*cast1);
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast0+alu10);
    long cast2 = ((long)(val1));
    long alu12 = (((long)(val5))*cast1);
    long alu13 = ((alu12&2147483647l)+(alu12>>31l));
    long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
    long alu15 = (cast2+alu14);
    long cast3 = ((long)(val2));
    long alu16 = (((long)(val6))*cast1);
    long alu17 = ((alu16&2147483647l)+(alu16>>31l));
    long alu18 = ((alu17<2147483647l)?alu17:(alu17+-2147483647l));
    long alu19 = (cast3+alu18);
    long cast4 = ((long)(val7));
    long alu20 = (((long)(val3))*cast1);
    long alu21 = ((alu20&2147483647l)+(alu20>>31l));
    long alu22 = ((alu21<2147483647l)?alu21:(alu21+-2147483647l));
    long alu23 = (cast4+alu22);
    long alu24 = (cast0-alu10);
    long alu25 = (cast2-alu14);
    long alu26 = (cast3-alu18);
    long alu27 = (cast4-alu22);
    int alu28 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu29 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
    int alu30 = ((alu19<2147483647l)?((int)(alu19)):((int)((alu19+-2147483647l))));
    int alu31 = ((alu23<2147483647l)?((int)(alu23)):((int)((alu23+-2147483647l))));
    int alu32 = ((alu24<0l)?((int)((alu24+2147483647l))):((int)(alu24)));
    int alu33 = ((alu25<0l)?((int)((alu25+2147483647l))):((int)(alu25)));
    int alu34 = ((alu26<0l)?((int)((alu26+2147483647l))):((int)(alu26)));
    int alu35 = ((alu27<0l)?((int)((alu27+2147483647l))):((int)(alu27)));
    *(data0_262144+alu1) = alu28;
    *(data0_262144+alu2) = alu29;
    *(data0_262144+alu3) = alu30;
    *(data0_262144+alu4) = alu35;
    *(data0_262144+alu5) = alu32;
    *(data0_262144+alu6) = alu33;
    *(data0_262144+alu7) = alu34;
    *(data0_262144+alu0) = alu31;
  }
}

void tinystark_evaluate_layer_18_3(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_16384, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 8192; Lidx0_0_0++) {
    int val0 = (*(data2_16384+((data3_<<13)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 8; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<4)+Lidx0_1);
      int alu1 = (alu0+8);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_4(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_8192, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 4096; Lidx0_0_0++) {
    int val0 = (*(data2_8192+((data3_<<12)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 16; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<5)+Lidx0_1);
      int alu1 = (alu0+16);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_5(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_4096, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 2048; Lidx0_0_0++) {
    int val0 = (*(data2_4096+((data3_<<11)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 32; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<6)+Lidx0_1);
      int alu1 = (alu0+32);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_6(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_2048, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 1024; Lidx0_0_0++) {
    int val0 = (*(data2_2048+((data3_<<10)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 64; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<7)+Lidx0_1);
      int alu1 = (alu0+64);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_7(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_1024, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 512; Lidx0_0_0++) {
    int val0 = (*(data2_1024+((data3_<<9)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 128; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<8)+Lidx0_1);
      int alu1 = (alu0+128);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_8(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_512, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 256; Lidx0_0_0++) {
    int val0 = (*(data2_512+((data3_<<8)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 256; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<9)+Lidx0_1);
      int alu1 = (alu0+256);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_9(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_256, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 128; Lidx0_0_0++) {
    int val0 = (*(data2_256+((data3_<<7)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 512; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<10)+Lidx0_1);
      int alu1 = (alu0+512);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_10(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_128, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 64; Lidx0_0_0++) {
    int val0 = (*(data2_128+((data3_<<6)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 1024; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<11)+Lidx0_1);
      int alu1 = (alu0+1024);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_11(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_64, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 32; Lidx0_0_0++) {
    int val0 = (*(data2_64+((data3_<<5)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 2048; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<12)+Lidx0_1);
      int alu1 = (alu0+2048);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_12(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_32, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 16; Lidx0_0_0++) {
    int val0 = (*(data2_32+((data3_<<4)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 4096; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<13)+Lidx0_1);
      int alu1 = (alu0+4096);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_13(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_16, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 8; Lidx0_0_0++) {
    int val0 = (*(data2_16+((data3_<<3)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 8192; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<14)+Lidx0_1);
      int alu1 = (alu0+8192);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_14(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_8, const int data3_) {
  for (int Lidx0_0_0 = 0; Lidx0_0_0 < 4; Lidx0_0_0++) {
    int val0 = (*(data2_8+((data3_<<2)+Lidx0_0_0)));
    for (int Lidx0_1 = 0; Lidx0_1 < 16384; Lidx0_1++) {
      int alu0 = ((data3_<<17)+(Lidx0_0_0<<15)+Lidx0_1);
      int alu1 = (alu0+16384);
      int val1 = (*(data1_262144+alu1));
      int val2 = (*(data1_262144+alu0));
      long cast0 = ((long)(val2));
      long alu2 = (((long)(val1))*((long)(val0)));
      long alu3 = ((alu2&2147483647l)+(alu2>>31l));
      long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
      long alu5 = (cast0+alu4);
      long alu6 = (cast0-alu4);
      int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
      int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
      *(data0_262144+alu1) = alu8;
      *(data0_262144+alu0) = alu7;
    }
  }
}

void tinystark_evaluate_layer_18_15(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_4, const int data3_) {
  int val0 = (*(data2_4+0));
  int val1 = (*(data2_4+1));
  int val2 = (*(data2_4+2));
  int val3 = (*(data2_4+3));
  for (int Lidx0_1 = 0; Lidx0_1 < 16384; Lidx0_1++) {
    int alu0 = ((data3_<<14)+Lidx0_1);
    int alu1 = (alu0+32768);
    int val4 = (*(data1_262144+alu1));
    int alu2 = (alu0+65536);
    int val5 = (*(data1_262144+alu2));
    int alu3 = (alu0+98304);
    int val6 = (*(data1_262144+alu3));
    int alu4 = (alu0+131072);
    int val7 = (*(data1_262144+alu4));
    int alu5 = (alu0+163840);
    int val8 = (*(data1_262144+alu5));
    int alu6 = (alu0+196608);
    int val9 = (*(data1_262144+alu6));
    int alu7 = (alu0+229376);
    int val10 = (*(data1_262144+alu7));
    int val11 = (*(data1_262144+alu0));
    long cast0 = ((long)(val5));
    long alu8 = (((long)(val6))*((long)(val1)));
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast0+alu10);
    long cast1 = ((long)(val7));
    long alu12 = (((long)(val8))*((long)(val2)));
    long alu13 = ((alu12&2147483647l)+(alu12>>31l));
    long alu14 = ((alu13<2147483647l)?alu13:(alu13+-2147483647l));
    long alu15 = (cast1+alu14);
    long cast2 = ((long)(val9));
    long alu16 = (((long)(val10))*((long)(val3)));
    long alu17 = ((alu16&2147483647l)+(alu16>>31l));
    long alu18 = ((alu17<2147483647l)?alu17:(alu17+-2147483647l));
    long alu19 = (cast2+alu18);
    long cast3 = ((long)(val11));
    long alu20 = (((long)(val4))*((long)(val0)));
    long alu21 = ((alu20&2147483647l)+(alu20>>31l));
    long alu22 = ((alu21<2147483647l)?alu21:(alu21+-2147483647l));
    long alu23 = (cast3+alu22);
    long alu24 = (cast0-alu10);
    long alu25 = (cast1-alu14);
    long alu26 = (cast2-alu18);
    long alu27 = (cast3-alu22);
    int alu28 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu29 = ((alu15<2147483647l)?((int)(alu15)):((int)((alu15+-2147483647l))));
    int alu30 = ((alu19<2147483647l)?((int)(alu19)):((int)((alu19+-2147483647l))));
    int alu31 = ((alu23<2147483647l)?((int)(alu23)):((int)((alu23+-2147483647l))));
    int alu32 = ((alu24<0l)?((int)((alu24+2147483647l))):((int)(alu24)));
    int alu33 = ((alu25<0l)?((int)((alu25+2147483647l))):((int)(alu25)));
    int alu34 = ((alu26<0l)?((int)((alu26+2147483647l))):((int)(alu26)));
    int alu35 = ((alu27<0l)?((int)((alu27+2147483647l))):((int)(alu27)));
    *(data0_262144+alu1) = alu35;
    *(data0_262144+alu2) = alu28;
    *(data0_262144+alu3) = alu32;
    *(data0_262144+alu4) = alu29;
    *(data0_262144+alu5) = alu33;
    *(data0_262144+alu6) = alu30;
    *(data0_262144+alu7) = alu34;
    *(data0_262144+alu0) = alu31;
  }
}

void tinystark_evaluate_layer_18_16(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_2, const int data3_) {
  int val0 = (*(data2_2+0));
  int val1 = (*(data2_2+1));
  for (int Lidx0_1 = 0; Lidx0_1 < 32768; Lidx0_1++) {
    int alu0 = ((data3_<<15)+Lidx0_1);
    int alu1 = (alu0+65536);
    int val2 = (*(data1_262144+alu1));
    int alu2 = (alu0+131072);
    int val3 = (*(data1_262144+alu2));
    int alu3 = (alu0+196608);
    int val4 = (*(data1_262144+alu3));
    int val5 = (*(data1_262144+alu0));
    long cast0 = ((long)(val3));
    long alu4 = (((long)(val4))*((long)(val1)));
    long alu5 = ((alu4&2147483647l)+(alu4>>31l));
    long alu6 = ((alu5<2147483647l)?alu5:(alu5+-2147483647l));
    long alu7 = (cast0+alu6);
    long cast1 = ((long)(val5));
    long alu8 = (((long)(val2))*((long)(val0)));
    long alu9 = ((alu8&2147483647l)+(alu8>>31l));
    long alu10 = ((alu9<2147483647l)?alu9:(alu9+-2147483647l));
    long alu11 = (cast1+alu10);
    long alu12 = (cast0-alu6);
    long alu13 = (cast1-alu10);
    int alu14 = ((alu7<2147483647l)?((int)(alu7)):((int)((alu7+-2147483647l))));
    int alu15 = ((alu11<2147483647l)?((int)(alu11)):((int)((alu11+-2147483647l))));
    int alu16 = ((alu12<0l)?((int)((alu12+2147483647l))):((int)(alu12)));
    int alu17 = ((alu13<0l)?((int)((alu13+2147483647l))):((int)(alu13)));
    *(data0_262144+alu1) = alu17;
    *(data0_262144+alu2) = alu14;
    *(data0_262144+alu3) = alu16;
    *(data0_262144+alu0) = alu15;
  }
}

void tinystark_evaluate_layer_18_17(int* restrict data0_262144, int* restrict data1_262144, int* restrict data2_1, const int data3_) {
  int val0 = (*(data2_1+0));
  for (int Lidx0_1 = 0; Lidx0_1 < 65536; Lidx0_1++) {
    int alu0 = ((data3_<<16)+Lidx0_1);
    int alu1 = (alu0+131072);
    int val1 = (*(data1_262144+alu1));
    int val2 = (*(data1_262144+alu0));
    long cast0 = ((long)(val2));
    long alu2 = (((long)(val1))*((long)(val0)));
    long alu3 = ((alu2&2147483647l)+(alu2>>31l));
    long alu4 = ((alu3<2147483647l)?alu3:(alu3+-2147483647l));
    long alu5 = (cast0+alu4);
    long alu6 = (cast0-alu4);
    int alu7 = ((alu5<2147483647l)?((int)(alu5)):((int)((alu5+-2147483647l))));
    int alu8 = ((alu6<0l)?((int)((alu6+2147483647l))):((int)(alu6)));
    *(data0_262144+alu1) = alu8;
    *(data0_262144+alu0) = alu7;
  }
}
