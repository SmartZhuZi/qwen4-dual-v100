"""Three holdout prompts with independent deterministic solvers."""
import itertools
def high():
    durations=[3,5,2,4,6,1,3,2]
    deps=[[],[],[0],[0,1],[1],[2,3],[3,4],[5,6]]
    end=[]
    for i,t in enumerate(durations):
        end.append(t+max([end[j] for j in deps[i]] or [0]))
    yield 'high_dag', '任务 A 到 H 耗时分别为 3,5,2,4,6,1,3,2 分钟。A 和 B 可同时从零时刻开始。C 等 A，D 等 A 和 B，E 等 B，F 等 C 和 D，G 等 D 和 E，H 等 F 和 G。资源无限，依赖都完成后立刻开工。只输出 JSON，键 finish 的值为按 A 至 H 顺序排列的最早完成时刻整数数组。',{'finish':end}
    jobs=[(0,4,8),(2,6,11),(4,7,7),(6,10,12),(7,9,10),(9,12,6),(10,13,11),(12,14,7)]
    candidates=[]
    for k in range(1,len(jobs)+1):
        for ids in itertools.combinations(range(len(jobs)),k):
            if all(jobs[i][1]<=jobs[j][0] for i,j in zip(ids,ids[1:])):
                candidates.append((sum(jobs[i][2] for i in ids),ids))
    value,ids=max(candidates)
    assert sum(v==value for v,_ in candidates)==1
    yield 'high_intervals', '一台机器最多同时接一份订单，订单不能拆分，结束和开始重合可衔接。下列八单按编号 1 到 8 给出 (开始,结束,收益) '+str(jobs)+'。选最大总收益的订单。只输出 JSON，键 profit 为整数收益，ids 为所选编号的升序整数数组。',{'profit':value,'ids':[i+1 for i in ids]}
    nums=[i for i in range(1,301) if i%7==3 and i%5==2 and i%3!=0]
    yield 'high_mod', '1 到 300（含端点）中，除以 7 余 3、除以 5 余 2，且不能被 3 整除的整数有哪些？只输出 JSON，键 values 为升序整数数组，sum 为这些整数的和。',{'values':nums,'sum':sum(nums)}
