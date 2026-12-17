#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <array>

// One per request, with no cross-request state. Only the number and IDs of
// unverified proposals may change. Sampling and the verifier are untouched.
struct DfWindow {
    struct Bin { double count=0, yes=0; };
    Bin bins[3][10]{};
    double ms[8]={8.9,9.8,10.6,11.5,12.7,13.8,15.4,16.8};
    double observed[8]{};
    int mode=0, rounds=0, shorter=0, longer=0, attempted=0, accepted=0;
    int offered=0, kept=0, first_reject=0, changed=-1;
    struct Key { int32_t t[3]{}; };
    struct Entry { Key key{}; int32_t next=-1; int strength=0; };
    std::array<Entry,1024> history{};
    Key tail{};int seen=0;
    DfWindow(){
        const char* opt=std::getenv("STRATA_WINDOW_POLICY");
        if(opt && opt[0]>='1' && opt[0]<='3' && !opt[1])mode=opt[0]-'0';
    }
    static void append(Key& key,int32_t id){
        key.t[0]=key.t[1];key.t[1]=key.t[2];key.t[2]=id;
    }
    static unsigned index(Key k) {
        uint32_t h=2166136261u;
        for(auto x:k.t) h=(h^uint32_t(x))*16777619u;
        return (h^(h>>16))&1023u;
    }
    static bool same(Key a,Key b) {
        return a.t[0]==b.t[0] && a.t[1]==b.t[1] && a.t[2]==b.t[2];
    }
    void verified(int32_t id){
        if(mode!=3)return;
        if(seen>=3){
            auto& e=history[index(tail)];
            if(!same(tail,e.key)||e.next!=id) e=Entry{tail,id,1};
            else e.strength=std::min(8,e.strength+1);
        }
        append(tail,id); ++seen;
    }
    Bin& bin(int i,double p){return bins[i<1?0:i<3?1:2][std::min(9,int(10*p))];}
    int choose(int fallback,int cap,const float* prob,int32_t* ids,int32_t anchor) {
        changed=-1;
        if(!mode||cap<2||cap>8||!prob||!ids)return fallback;
        for(int i=0;i<cap-1;i++)if(!(prob[i]>=0 && prob[i]<=1))return fallback;
        if(mode==1) {
            double chain=1; int t=1;
            while(t<cap && (chain*=prob[t-1])>=0.50)++t;
            shorter+=t<fallback;longer+=t>fallback;return t;
        }
        // Shrink empirical conditional probabilities towards the selector.
        // Low-confidence bins tend to overestimate continuation success.
        double reach=1, tokens=1, best=1/ms[0];
        int width=1;
        Key context=tail;
        bool match=mode==3 && seen>=3 && tail.t[2]==anchor;
        int candidate=-1,at=-1;
        for(int i=0;i<cap-1;++i){
            double p=prob[i];
            auto& b=bin(i,p);
            double prior=p*(0.72+0.28*p);
            double chance=(12*prior+b.yes)/(12+b.count);
            if(match) {
                const auto& e=history[index(context)];
                if(e.strength>=2 && same(e.key,context)) {
                    const double q=std::min(.985,1.-.45/(1+e.strength));
                    if(e.next==ids[i]) chance=std::max(chance,q);
                    else if(p<.65){
                        at=i;candidate=e.next;
                        chance=q;match=false;
                    }
                }
                append(context,ids[i]);
            }
            reach*=chance;tokens+=reach;
            int t=i+2;
            double rate=tokens/ms[t-1];
            if(rate>best*1.006){best=rate;width=t;}
            // Later guesses condition on the original prefix.
            if(at>=0)break;
        }
        if(at>=0 && at<width-1){changed=at;ids[at]=candidate;}
        shorter+=width<fallback;longer+=width>fallback;
        return width;
    }
    void observe(int t,int a,const float* prob,double elapsed) {
        if(!mode||t<1||t>8||a<0||a>=t)return;
        ++rounds;offered+=t-1;kept+=a;first_reject+=t>1 && a==0;
        if(changed>=0 && changed<t-1 && a>=changed){++attempted;accepted+=a>changed;}
        if(mode==1)return;
        for(int i=0;i<t-1 && i<=a;i++){
            if(i==changed || !(prob[i]>=0 && prob[i]<=1))continue;
            auto& b=bin(i,prob[i]);
            b.count=.98*b.count+1;
            b.yes=.98*b.yes+(i<a);
        }
        // Robust EWMA per width. Discard capture/setup and severe outliers.
        int j=t-1;
        if(elapsed>ms[j]*.5 && elapsed<ms[j]*1.6){
            observed[j]+=1;
            ms[j]+=(elapsed-ms[j])/std::min(24.,observed[j]+5.);
        }
    }
    void report()const{
        if(mode)std::fprintf(stderr,"df-window mode=%d rounds=%d offered=%d kept=%d shorter=%d longer=%d first_reject=%d corrections=%d correct=%d\n",
            mode,rounds,offered,kept,shorter,longer,first_reject,attempted,accepted);
    }
};
