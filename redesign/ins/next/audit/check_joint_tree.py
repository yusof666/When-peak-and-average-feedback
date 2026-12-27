import json,itertools
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
@lru_cache(None)
def trees(b):
 if b==0:return {(0,)}
 out={(0,)}
 for a in trees(b-1):
  for c in trees(b-1):out.add(tuple(sorted([x+1 for x in a+c])))
 return out
def phi(x,b):
 if x>=b:return 1-F(1,2**b)
 j=x.numerator//x.denominator
 return (1-F(1,2**j))+(x-j)*F(1,2**(j+1))
bad=[];nt=0;coverage=0; constructions=0;direction_checks=0;max_gap=F()
for b in range(5):
 for depths in sorted(trees(b)):
  nt+=1;j=min(depths);n=len(depths);bound=1+F(2**b)*(1-F(1,2**j))
  if n>bound:bad.append(['leaf count',b,depths,str(bound)])
  for m in range(3,25):
   for h in range(1,m):
    for c in range(h,min(m,h*n)+1):
     rem=c;groups=[]
     for depth in depths:
      hits=min(rem,h);rem-=hits;groups.append(hits)
     groups[0]+=m-c
     if rem or sum(groups)!=m or sum(min(v,h) for v in groups)!=c:bad.append(['assignment',b,depths,m,h,c,groups]);continue
     avg=sum((F(n0*dep,m) for n0,dep in zip(groups,depths)),F());lhs=F(c,m);rhs=F(h,m)*(1+2**b*phi(min(F(b),avg),b));coverage+=1
     if lhs>rhs:bad.append(['bound',b,depths,m,h,c,str(avg),str(lhs),str(rhs)])
     max_gap=max(max_gap,rhs-lhs)
for b in range(5):
 K=2**b
 for j in range(b+1):
  n=1+K-2**(b-j)
  for m in range(3,25):
   for h in range(1,m):
    if K*h>m:continue
    # Base leaves use disjoint consecutive sets; rotate both support and omissions together.
    blocks=[set(range(i*h,(i+1)*h)) for i in range(n)]
    for direction in range(m):
     hit=F();length=F()
     for shift in range(m):
      offset=(direction-shift)%m
      leaf=next((i for i in range(1,n) if offset in blocks[i]),0)
      if offset in blocks[leaf]:hit+=F(1,m)
      length+=F(j if leaf==0 else b,m)
     wanted=F(h*n,m);expected=F(j)+F((b-j)*h*(n-1),m)
     if hit!=wanted or length!=expected:bad.append(['construction',b,j,m,h,direction,str(hit),str(wanted),str(length),str(expected)])
     direction_checks+=1
    constructions+=1
result={'max_depth':4,'depth_multiset_counts':{str(b):len(trees(b)) for b in range(5)},'tree_shapes_checked':nt,'coverage_cases':coverage,'construction_parameter_cases':constructions,'direction_checks':direction_checks,'largest_slack':str(max_gap),'counterexample_count':len(bad),'counterexamples':bad,'method':'Exact Fraction. Full binary tree depth multisets deduplicated recursively; for each feasible hit count, fill shallow leaves to h and assign all non-hits to a shallowest leaf. Construction tested for each direction under all cyclic shifts, which give uniform location marginals.','limitations':['The count-preserving leaf assignment is used as the stated shortest-cost rule; its optimality is not separately enumerated over all assignments.','Uniform cyclic shifts reproduce the relevant per-direction marginals; arbitrary joint permutation statistics are not checked.']}
Path(__file__).with_name('joint_tree_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
