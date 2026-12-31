// Read-only snapshot operation for an ordinary cached inference service.
#include "active.cpp"

extern "C" {
void* snapshot(void* state) {
    try {return new active::Engine(*static_cast<active::Engine*>(state));}
    catch(...){return nullptr;}
}
std::int64_t footprint(void* state) {
    auto &e=*static_cast<active::Engine*>(state);
    int64_t bytes=sizeof(e)+sizeof(double)*e.y.size();
    for(const auto& t:e.words)bytes+=sizeof(t)+t.size()*sizeof(int);
    for(const auto& t:e.bank)bytes+=t.size()*sizeof(active::Particle);
    return bytes;
}
}
