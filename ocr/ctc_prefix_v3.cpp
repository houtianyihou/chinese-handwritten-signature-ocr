// Log-domain CTC prefix beam. Blank and repeated-label alignments remain separate.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
constexpr float NEG = -std::numeric_limits<float>::infinity();
inline float log_add(float a, float b) {
    if (a < b) std::swap(a, b);
    if (b == NEG || b - a < -18.0f) return a;
    return a + std::log1p(std::exp(b - a));
}
inline float exact_add(float a, float b) {
    if (a < b) std::swap(a,b);
    if (b == NEG) return a;
    return a + std::log1p(std::exp(b-a));
}
inline uint64_t pair_key(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}
struct Priors {
    std::vector<float> unigram, backoff, surname, given;
    std::unordered_map<uint64_t, float> bigram;
    float extend(int prev, int token, bool names) const {
        float score = unigram[token];
        if (prev) {
            auto it = bigram.find(pair_key(prev,token));
            score = it == bigram.end() ? score + backoff[prev] : it->second;
        }
        if (names) score += prev ? given[token] : surname[token];
        return score;
    }
};
struct Node {
    int parent, token, depth;
    float prior;
};
struct State {
    int node;
    float blank = NEG, nonblank = NEG, score = NEG;
};

void one(const Priors &priors, const int* ids, const float* probs, const float* blanks,
         int steps, int top, int beam, int out_k, bool names, float alpha, float gamma,
         float eta, int ink_width, int* seq, int stride, int* lengths, float* acoustic, float* prior_out) {
    std::vector<Node> nodes{{-1,0,0,0}};
    std::unordered_map<uint64_t,int> trie;
    std::vector<State> active{{0,0,NEG,0}};
    std::vector<int> slots(1,-1);
    std::vector<State> next;
    next.reserve(beam*(top+1));
    const int max_chars = std::max(1, ink_width / 20);
    std::vector<float> inv_length(steps+1, 1.0f);
    if (gamma != 0.0f)
        for (int n=0; n<=steps; ++n)
            inv_length[n] = std::pow((5.0f+n)/6.0f, -gamma);
    for (int t=0; t<steps; ++t) {
        next.clear();
        auto slot = [&](int id)->State& {
            if (slots[id] < 0) {
                slots[id] = static_cast<int>(next.size());
                next.push_back({id});
            }
            return next[slots[id]];
        };
        float max_p = std::max(blanks[t], probs[t*top]);
        for (const State &s : active) {
            const float summed = log_add(s.blank, s.nonblank);
            State &stay = slot(s.node);
            stay.blank = log_add(stay.blank, summed + blanks[t]);
            // Copy before creating children: nodes may reallocate.
            const Node node = nodes[s.node];
            for (int j=0;j<top;++j) {
                int token = ids[t*top+j];
                const float p = probs[t*top+j];
                if (p < max_p-14.0f) break;
                if (token == 0) continue;
                float source = summed;
                if (token == node.token) {
                    auto &same = slot(s.node);
                    same.nonblank = log_add(same.nonblank,s.nonblank+p);
                    source = s.blank;
                }
                if (source == NEG) continue;
                uint64_t key = pair_key(s.node,token);
                auto result = trie.emplace(key, static_cast<int>(nodes.size()));
                int id = result.first->second;
                if (result.second) {
                    nodes.push_back({s.node,token,node.depth+1,node.prior+priors.extend(node.token,token,names)});
                    slots.push_back(-1);
                }
                auto &child = slot(id);
                child.nonblank = log_add(child.nonblank, source+p);
            }
        }
        for (auto &s : next) {
            const auto &n = nodes[s.node];
            s.score = (log_add(s.blank,s.nonblank)+alpha*n.prior)*inv_length[n.depth] - eta*std::max(0,n.depth-max_chars);
            slots[s.node] = -1;
        }
        int count = std::min(beam, static_cast<int>(next.size()));
        std::partial_sort(next.begin(),next.begin()+count,next.end(),[](const State& a, const State& b) {
            return a.score > b.score || (a.score == b.score && a.node < b.node);
        });
        active.assign(next.begin(),next.begin()+count);
    }
    for (int k=0; k<out_k && k<static_cast<int>(active.size()); ++k) {
        const auto &s=active[k];
        int id=s.node, n=nodes[id].depth;
        lengths[k]=n; acoustic[k]=log_add(s.blank,s.nonblank); prior_out[k]=nodes[id].prior;
        for (int i=n-1; i>=0; --i) { seq[k*stride+i]=nodes[id].token; id=nodes[id].parent; }
    }
}
}

extern "C" void* make_priors(int n, const float* un, const float* back, const float* sur,
                             const float* given, int npairs,const uint64_t* keys,const float* values) {
    auto* p = new Priors{{un,un+n},{back,back+n},{sur,sur+n},{given,given+n},{}};
    p->bigram.reserve(npairs);
    for (int i=0; i<npairs; ++i) p->bigram[keys[i]]=values[i];
    return p;
}
extern "C" void free_priors(void* p) { delete static_cast<Priors*>(p); }

extern "C" void decode_batch(void* table, int batch, int time, int top, int beam, int out_k,
      const int* ids,const float* probs,const float* blanks,const int* sizes,const int* names,
      const int* widths,float alpha,float gamma,float eta,int* sequences,int* lengths,float* acoustics,float* prior_out) {
    auto &priors = *static_cast<Priors*>(table);
    #pragma omp parallel for if(batch >= 8) num_threads(4) schedule(dynamic, 2)
    for (int i=0;i<batch;++i)
        one(priors, ids+i*time*top,probs+i*time*top,blanks+i*time,sizes[i],top,beam,out_k,names[i],
            alpha,gamma,eta,widths[i],sequences+i*out_k*time,time,lengths+i*out_k,acoustics+i*out_k,prior_out+i*out_k);
}

// Exact forward sum for a fixed CTC transcript. The compact input contains blank
// and all target classes; its normalization is still over the entire vocabulary.
extern "C" void exact_candidates(int b,int time,int classes,int candidates,
    const float* compact,const int* sizes,const int* sequences,const int* lens,float* out) {
    #pragma omp parallel for if(b*candidates >= 24) num_threads(4) schedule(dynamic,2)
    for (int ix=0; ix<b*candidates; ++ix) {
        int sample=ix/candidates, n=lens[ix], T=sizes[sample];
        if (n<0) {out[ix]=NEG; continue;}
        const int* seq=sequences+ix*time;
        const float* probs=compact+sample*time*classes;
        std::vector<float> prev(2*n+1,NEG), cur(2*n+1,NEG);
        prev[0]=0.f;
        for(int t=0;t<T;++t) {
            const float* p=probs+t*classes;
            for(int s=0; s<=2*n; ++s) {
                int token=s%2 ? seq[s/2] : 0;
                float v=prev[s];
                if (s) v=exact_add(v,prev[s-1]);
                if (s>1 && s%2 && seq[s/2]!=seq[s/2-1]) v=exact_add(v,prev[s-2]);
                cur[s]=v+p[token];
            }
            prev.swap(cur);
        }
        out[ix]=n ? exact_add(prev[2*n],prev[2*n-1]) : prev[0];
    }
}

// Score candidates from any generator, including the stochastic frame paths.
extern "C" void candidate_priors(void* table,int batch,int time,int candidates,
        const int* sequences,const int* lengths,const int* names,float* out) {
    const auto &p=*static_cast<Priors*>(table);
    for (int i=0;i<batch*candidates;++i) {
        float score=0.0f;
        int prev=0;
        for(int j=0;j<lengths[i];++j) {
            int token=sequences[i*time+j];
            score+=p.extend(prev,token,names[i/candidates]);
            prev=token;
        }
        out[i]=score;
    }
}
