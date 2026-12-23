static bool matched(const void *const *p, size_t count, unsigned which,
                    unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned sm) {
    if (count!=29 || (which!=1 && which!=2) || gz!=1 || bx!=32 || by!=8 || bz!=1 || sm!=48384) return false;
    bool fused=which==2;
    if(!rd8(p[0]) || !rd8(p[2]) || !rd8(p[5]) || !!rd8(p[1])!=fused ||
       rd8(p[3]) || rd8(p[4]) || rd8(p[6]) || rd8(p[7]) || rd8(p[10]) || rd8(p[11])) return false;
    if((rd8(p[2])&15) || (fused && rd4(p[8])!=2)) return false;
    unsigned rows=rd4(p[13]),b=rd4(p[15]);
    if(fused ? !(rows==12288 && b==16 && gx==4 && gy==192) :
        !(gy==1 && gx==rows/32 && ((b==16 && (rows==4096 || rows==8192)) || (b==48 && rows==4096)))) return false;
    if(rd4(p[14])!=256 || rd4(p[16])!=256 || rd4(p[17])!=rows ||
       rd4((const char*)p[12]+8)!=b || rd4((const char*)p[28]+8)!=4) return false;
    for(int j=18;j<=23;j+=5){
        if(rd4((const char*)p[j]+8)!=1 || rd4((const char*)p[j+1]+8)!=1 ||
           rd4(p[j+2])!=rows*b || rd4(p[j+3])!=b*72*256 || rd4(p[j+4])!=rows*256) return false;
    }
    return true;
}
