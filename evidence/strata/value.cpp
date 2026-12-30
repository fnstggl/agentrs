// Summaries of finite-bank experiments. The input arrays are row-major.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Byte = std::uint8_t;
constexpr int radix = 33, groups = radix * radix;

double prob(double x) { return std::clamp(x, 0., 1.); }

struct Workspace {
    const int n, g;
    const Byte *goals;
    const double *weight;
    const double inv;
    std::array<int, groups> head, used{};
    std::vector<int> link, index;
    std::vector<double> support, similarity;
    std::vector<Byte> codes;

    Workspace(int size, int width, const Byte *labels, const double *prior)
        : n(size), g(width), goals(labels), weight(prior), inv(1./g),
          link(n), index(n), support(n), similarity(n), codes(n) {
        head.fill(-1);
    }

    void score(const Byte *column, const Byte *anchor, double *out) {
        int count = 0;
        for(int i=n-1; i>=0; --i) {
            if(weight[i] == 0.) continue;
            const int bin = radix * int(anchor[i]) + column[i];
            link[i] = head[bin];
            head[bin] = i;
            if(link[i] < 0) used[count++] = bin;
        }
        double entropy = 0., collision = 0., largest = 0.;
        double bayes = 0., resample = 0., atom = 0.;
        for(int b=0; b<count; ++b) {
            const int bin = used[b], first = head[bin], second = link[first];
            head[bin] = -1;
            double mass = weight[first];
            if(second < 0) {
                // One possible response vector, all three decisions agree.
                bayes += mass;
                resample += mass;
                atom += mass;
            } else if(link[second] < 0) {
                const double x = mass, y = weight[second];
                mass += y;
                const Byte *u = goals + first*g, *v = goals + second*g;
                int same = 0;
                for(int k=0; k<g; ++k) same += u[k] == v[k];
                const double best = std::max(x,y) + std::min(x,y)*(same*inv);
                bayes += best;
                atom += best;
                resample += mass - 2.*(x/mass)*y*((g-same)*inv);
            } else {
                int length = 0;
                mass = 0.;
                for(int i=first; i>=0; i=link[i]) {
                    index[length] = i;
                    support[length] = weight[i];
                    mass += weight[i];
                    similarity[length++] = 0.;
                }
                // For a goal k, h[r] is the joint mass in this bin predicting r.
                // Each atom earns exactly h[its own prediction] on this goal.
                double best_per_goal = 0.;
                for(int k=0; k<g; ++k) {
                    double h[49]{};
                    double high = 0.;
                    for(int j=0; j<length; ++j) {
                        const Byte r = goals[index[j]*g+k];
                        codes[j] = r;
                        h[r] += support[j];
                        high = std::max(high, h[r]);
                    }
                    best_per_goal += high;
                    for(int j=0; j<length; ++j) similarity[j] += h[codes[j]];
                }
                double high = 0., paired = 0.;
                for(int j=0; j<length; ++j) {
                    high = std::max(high, similarity[j]);
                    paired += (support[j]/mass)*similarity[j];
                }
                bayes += best_per_goal*inv;
                atom += high*inv;
                resample += paired*inv;
            }
            entropy -= mass*std::log2(mass);
            collision += mass*mass;
            largest = std::max(largest, mass);
        }
        out[0] = count==1 ? 0. : std::max(entropy, 0.);
        out[1] = count==1 ? 1. : prob(collision);
        out[2] = count;
        out[3] = count==1 ? 1. : prob(largest);
        out[4] = prob(bayes);
        out[5] = prob(resample);
        out[6] = prob(atom);
    }
};
}

// The wrapper normalizes nonnegative finite weights and transposes replies.
extern "C" int measure_banks(int n, int w, int g, const Byte *reply, const Byte *goal,
                             const double *mass, const Byte *anchor, double *out) {
    if(n<1 || n>65536 || w<1 || w>65536 || g<1 || g>4096 ||
       !reply || !goal || !mass || !anchor || !out) return -1;
    double total = 0.;
    for(int i=0; i<n; ++i) {
        if(!std::isfinite(mass[i]) || mass[i]<0. || anchor[i]>=radix) return -1;
        total += mass[i];
    }
    if(std::abs(1.-total)>1e-10) return -1;
    for(int i=0; i<n*g; ++i) if(goal[i]>=49) return -1;
    try {
        Workspace workspace(n,g,goal,mass);
        for(int j=0; j<w; ++j) {
            const Byte *row = reply + std::size_t(j)*n;
            for(int i=0; i<n; ++i) if(row[i]>=radix) return -1;
            workspace.score(row,anchor,out+7*j);
        }
        return 0;
    } catch(...) { return -2; }
}
