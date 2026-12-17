from pathlib import Path
import sys,subprocess,shlex,difflib
s=Path('generate.py').read_text()
exec(s[:s.index("s=(src/'engine/src/core/expert_cache.cpp'")])
src0=(src/'engine/src/core/expert_cache.cpp').read_text()
a=Path('expert_cache.cpp').read_text()
a=a.replace('namespace strata::core {','''#include <functional>
#include <chrono>
extern void ep_swap_pages(unsigned char*,unsigned char*,int);
static std::function<void(bool)> ep_flip;
static void* ep_left=nullptr;
static void* ep_right=nullptr;
void ep_change_placement(bool split){if(ep_flip)ep_flip(split);}
namespace strata::core {''',1)
a=a.replace('        first=nullptr;',Path('relocate.inc').read_text()+'        first=nullptr;')
a=a.replace('void ExpertCache::release_segmented() {','''void ExpertCache::release_segmented() {
    if(this==ep_left || this==ep_right){ep_flip={};ep_left=ep_right=nullptr;}''')
assert 'ep_flip=[' in a
s=s[:s.index("s=(src/'engine/src/core/expert_cache.cpp'")].replace("Path(unit+'.cpp')","Path('relocate.cpp')").replace("Path(unit+'.patch')","Path('relocate.patch')").replace("unit+'.cpp','-o',unit+'.o'","'relocate.cpp','-o','relocate.o'")
exec(s)
compile_obj("expert_cache",src0,a)
