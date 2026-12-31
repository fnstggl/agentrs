// Independent best insertion by direct scores over all 24 final ranks.
// The first slot uses one voter. Each remaining slot uses three.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>

namespace {
using Order = std::array<int, 24>;
using Triple = std::array<Order, 3>;
using Weight = int64_t;
using Matrix = std::array<std::array<Weight, 25>, 25>;

Weight score(const Triple &t, int n, const Matrix &m) {
    int times[25][25] = {};
    for (int voter = 0; voter < n; ++voter) {
        for (int i = 0; i < 24; ++i) {
            for (int j = 0; j < i; ++j) ++times[t[voter][i]][t[voter][j]];
        }
    }
    Weight sum = 0;
    for (int a = 1; a <= 24; ++a)
        for (int b = 1; b <= 24; ++b)
            if (2 * times[a][b] > n) sum += m[a][b];
    return sum;
}

// Fix all other ballots. The coefficient for a>b is zero if the
// remaining voters already agree. Otherwise this ballot decides.
Matrix free_pairs(const Triple &t, int n, int active, const Matrix &m, int &free) {
    int signed_votes[25][25] = {};
    for (int v = 0; v < n; ++v) if (v != active) {
        for (int i = 0; i < 24; ++i) for (int j = 0; j < i; ++j) {
            ++signed_votes[t[v][i]][t[v][j]];
            --signed_votes[t[v][j]][t[v][i]];
        }
    }
    Matrix result = m;
    for (int a = 1; a <= 24; ++a) for (int b = 1; b <= 24; ++b) {
        if (signed_votes[a][b]) result[a][b] = 0;
        else free += a != b;
    }
    return result;
}

// Test all final ranks independently. Prefer staying, then higher positions
// in increasing distance order, then lower positions in increasing distance.
Weight reinsert(Order &row, int a, const Matrix &d) {
    Order small{};
    std::remove_copy(row.begin(), row.end(), small.begin(), a);
    int start = std::find(row.begin(), row.end(), a) - row.begin();
    auto key = [start](int p) {return p >= start ? p-start : 24+start-p;};
    int choice = -1;
    Weight greatest = std::numeric_limits<Weight>::min(), prior = 0;
    for (int p = 0; p < 24; ++p) {
        Weight value = 0;
        for (int j = 0; j < 23; ++j) {
            // Only a's direct relationships can change with this insertion.
            value += j < p ? d[a][small[j]] : d[small[j]][a];
        }
        if (p == start) prior = value;
        if (value > greatest || (value == greatest && key(p) < key(choice))) {
            greatest = value;
            choice = p;
        }
    }
    if (choice != start) {
        std::copy_n(small.begin(), choice, row.begin());
        row[choice] = a;
        std::copy(small.begin()+choice, small.begin()+23, row.begin()+choice+1);
    }
    return greatest-prior;
}
}

extern "C" int reference_ballots(int *orders, const int *utility, int *bill) {
    Matrix m{};
    for (int a = 0; a <= 24; ++a) for (int b = 0; b <= 24; ++b) {
        m[a][b] = utility[25*a+b];
        if (a && b && m[a][b] != -Weight(utility[25*b+a])) return 1;
    }
    for (int i = 0; i < 13; ++i) {
        Triple voter{};
        int n = i ? 3 : 1;
        int *record = bill+4*i;
        std::fill_n(record,4,0);
        for (int v = 0; v < n; ++v) {
            int *row = orders+75*i+25*v;
            if (*row) return 2;
            std::copy_n(row+1,24,voter[v].begin());
            auto sorted = voter[v];
            std::sort(sorted.begin(),sorted.end());
            for (int k = 0; k < 24; ++k) if (sorted[k] != k+1) return 3;
        }
        Weight objective = score(voter,n,m);
        for (int sweep = 0; sweep < 4; ++sweep) {
            ++record[0];
            record[1] += n*24*23;
            Weight before = objective;
            for (int b = 0; b < n; ++b) {
                auto d = free_pairs(voter,n,b,m,record[2]);
                for (int a = 1; a <= 24; ++a) {
                    auto diff = reinsert(voter[b],a,d);
                    if (diff < 0) return 4;
                    record[3] += diff > 0;
                    objective += diff;
                }
                if (score(voter,n,m) != objective) return 5;
            }
            if (before == objective) break;
        }
        for (int v = 0; v < n; ++v)
            std::copy(voter[v].begin(),voter[v].end(),orders+75*i+25*v+1);
    }
    return 0;
}
