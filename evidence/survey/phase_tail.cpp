// Native fixture. External reference from scaled one-dimensional integration.
#include "phase.cpp"
#include <cassert>
#include <cstdio>

int main(){
    long double maximum=0.;
    for(long double a:{8.L,9.L,40.L,43.36L,100.65L,322.9L,1000.L}) {
        long double integral=0.;
        constexpr int n=120000;
        for(int j=0;j<=n;j++) {
            long double u=64.L*j/n;
            int w=(j==0||j==n)?1:((j&1)?4:2);
            integral+=w*expl(-u-u*u/(2*a*a));
        }
        integral*=64.L/(3*n*a);
        long double logp=-a*a/2-logl(2*acosl(-1.L))/2+logl(integral);
        auto value=truncate_site(-double(a));
        assert(isfinite(value.logmass) && fabs(value.logmass-logp)<1.e-8L);
        assert(fabs(value.shift-1/integral)<1.e-8L);
        maximum=max(maximum,fabs(value.curvature-(1/integral-a)/integral));
        assert(value.curvature>=0. && value.curvature<=1.);
    }
    assert(maximum<1.e-7L);
    printf("Max absolute curvature deviation %.4Lg\n",maximum);
}
