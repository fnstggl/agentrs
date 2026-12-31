// A seat contributes one overlapping vote iff its item is in the open-bin mask.
#include <cstdint>
using U = unsigned char;
extern "C" void overlap(const U* item_bits, const U* open, U* out, int rows, int cols) {
    for (int j=0; j<cols; ++j) out[j]=0;
    for (int i=0; i<rows; ++i) {
        const auto accept=open[i];
        const auto* row=item_bits+i*cols;
        for (int j=0; j<cols; ++j) out[j]+=(row[j]&accept)!=0;
    }
}
