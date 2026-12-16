from pathlib import Path
s=Path('../fast/native_mmvq.cu').read_text()
s=s[:s.index('template<class F,int C>\nbool q8_fixed_dispatch')]
s=s.replace('void q8_fixed(', 'void tp_q8(').replace('float* __restrict__ y, int n_out) {\n    constexpr int NW=4','float* __restrict__ y, int n_out,int pitch) {\n    constexpr int NW=4')
k=s.index("void tp_q8(")
s=s[:k]+s[k:].replace('std::size_t(j) * n_out + row0','std::size_t(j) * pitch + row0')
assert 'int pitch' in s[k:] and ' * pitch + row0' in s[k:]
Path('q8part.cuh').write_text(s+'\n} }\n')
