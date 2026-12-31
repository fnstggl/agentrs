// One-site conditional likelihood increments from the independent feature rows.
#include "read_binding.cpp"

extern "C" void evidence_total(int width,int orders,int count,
                               const int *arcs,const int *x,const int *y,
                               const double *bank,double *out) {
    constexpr int choices[]={-2,-1,1,2};
    for(int b=0;b<count;b++,x+=orders*12,y+=orders*12){
        for(int j=0;j<(width==2?6:18);j++,bank+=33){
            Row t[384]{};
            build(width,arcs+width*j,orders,x,y,t);
            Fit base{};
            for(int i=1;i<14;i++)base[i]=int(bank[i]);
            double total=0;
            double logratios[14][4]={};
            for(int r=0;r<orders*12;r++){
                int polarity=t[r].y*t[r].sign;
                int prediction=polarity*t[r].score(base);
                total+=fee[prediction+8];
                for(int h=0;h<t[r].n;h++){
                    int k=t[r].id[h];
                    int scale=polarity*t[r].c[k];
                    int other=prediction-scale*base[k];
                    for(int z=0;z<4;z++)
                        logratios[k][z]+=fee[8+other+scale*choices[z]]-fee[8+prediction];
                }
            }
            for(int k=1;k<14;k++){
                auto& change=logratios[k];
                double top=max(change[0],change[3]);
                if(k>1)top=max(top,max(change[1],change[2]));
                double sum=0;
                for(int z=0;z<4;z++)
                    if(k!=1||abs(choices[z])==2)sum+=exp(change[z]-top);
                total+=top+log(sum/(k==1?2:4));
            }
            *out++=total;
        }
    }
}
