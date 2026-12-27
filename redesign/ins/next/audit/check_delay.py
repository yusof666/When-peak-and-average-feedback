import itertools, math, json, functools
from pathlib import Path

def bits(m,k):return [sum(1<<x for x in c) for c in itertools.combinations(range(m),k)]
def pairval(D,a,b):return max((D&a).bit_count(),(D&b).bit_count())
def graph_min(v,alpha,upper):
 # Every (alpha+1)-subset must contain a selected edge; exact branch-and-bound set cover.
 edges=bits(v,2); subsets=bits(v,alpha+1)
 target=(1<<len(subsets))-1
 covers=[sum(1<<i for i,s in enumerate(subsets) if e&s==e) for e in edges]
 candidates=[[j for j,e in enumerate(edges) if e&s==e] for s in subsets]
 seen={}; best=upper
 def search(covered,used):
  nonlocal best
  if covered==target: best=min(best,used); return
  if used>=best or seen.get(covered,10**9)<=used:return
  seen[covered]=used
  uncovered=target^covered
  most=max(((c&uncovered).bit_count() for c in covers),default=0)
  if not most or used+(uncovered.bit_count()+most-1)//most>=best:return
  chosen=min((i for i in range(len(subsets)) if (uncovered>>i)&1),key=lambda i:len(candidates[i]))
  for j in sorted(candidates[chosen],key=lambda j:(covers[j]&uncovered).bit_count(),reverse=True): search(covered|covers[j],used+1)
 search(0,0)
 return best,len(seen)

def build(v,s):
 groups=[list(range(i,v,s)) for i in range(s)]
 return [sum(1<<i for i in e) for group in groups for e in itertools.combinations(group,2)]
cases=0; codes=0; graph_cases=0; failures=[]; dpstates=0; cached={}
for m in range(3,8):
 for d in range(1,m):
  supports=bits(m,d)
  for h in range(1,m):
   for L in range(m-h+1):
    v=m-L; options=bits(v,h); best=-1; maxdiff=-1
    for i,a in enumerate(options):
     for b in options[i:]:
      val=sum(pairval(D,a,b) for D in supports); codes+=1
      if val>best:best=val; maxdiff=(a&~b).bit_count()
      elif val==best:maxdiff=max(maxdiff,(a&~b).bit_count())
    t=min(h,v-h)
    if maxdiff!=t:failures.append({'type':'one_bit','m':m,'d':d,'h':h,'L':L,'expected_difference':t,'best_difference':maxdiff})
    full=sum(max((D&a).bit_count() for a in options) for D in supports)
    hyper=sum(min(h,(D&((1<<v)-1)).bit_count()) for D in supports)
    if full!=hyper:failures.append({'type':'full_mean','m':m,'d':d,'h':h,'L':L})
    actual=full==len(supports)*min(d,h); pred=L<=max(0,d-h)
    if actual!=pred:failures.append({'type':'full_feasibility','m':m,'d':d,'h':h,'L':L})
    if h==2 and d>=2 and actual:
     alpha=d-L-1; s=alpha; graph=build(v,s); key=(v,alpha)
     if key not in cached:cached[key]=graph_min(v,alpha,len(graph))
     minimum,states=cached[key]; dpstates+=states;graph_cases+=1
     if minimum!=len(graph):failures.append({'type':'graph_min','m':m,'d':d,'h':h,'L':L,'computed':minimum,'formula':len(graph)})
     if any(not any(edge&D==edge for edge in graph) for D in supports):failures.append({'type':'graph_coverage','m':m,'d':d,'h':h,'L':L})
    cases+=1
large=[]; sup16=bits(16,12)
for L in range(15):
 v=16-L; s=v-(16-12)-1
 if s<=0:
  large.append({'L':L,'feasible':False,'reason':'s <= 0; some 12-subsets contain fewer than two available indices'}); continue
 edges=build(v,s); bad=sum(not any(e&D==e for e in edges) for D in sup16)
 large.append({'L':L,'feasible':True,'v':v,'s':s,'messages':len(edges),'supports':len(sup16),'uncovered':bad})
 if bad:failures.append({'type':'large_coverage','L':L,'uncovered':bad})
out={'command':'python redesign/ins/next/audit/check_delay.py','method':'Enumerate all d-subsets and all singleton/two-candidate h-set codebooks (allow identical pairs), compare total intersections exactly. For h=2, exact branch-and-bound set cover chooses available edges so every (d-L)-subset of available vertices contains an edge; derived equivalence to coverage of all supports. The candidate balanced disjoint cliques supply a feasible incumbent; pruning uses only an admissible count lower bound. Large construction checks all 1820 size-12 supports per feasible L.','scope':'m=3..7, d=1..m-1, h=1..m-1, L=0..m-h; plus m=16,d=12,h=2,L=0..14 coverage only','small_parameter_cases':cases,'enumerated_codebooks':codes,'graph_cases':graph_cases,'unique_graph_problems':len(cached),'graph_search_states_summed_by_case':dpstates,'counterexample_count':len(failures),'counterexamples':failures,'large_checks':large}
Path(__file__).with_name('delay_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:out[k] for k in ('small_parameter_cases','enumerated_codebooks','graph_cases','unique_graph_problems','counterexample_count','large_checks')}))

