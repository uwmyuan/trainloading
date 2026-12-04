# -*- coding: utf-8 -*-
"""
Created on Mon Apr 29 20:52:14 2024

@author: 32018
"""

from pyomo.environ import *
import numpy as np
import csv
import pandas as pd
import math
from pyomo.opt import SolverFactory

model = ConcreteModel()

#导入数据并转为矩阵
data=u'cargo.CSV'
datapro=pd.read_csv(data, header=None)
list=datapro.values.tolist()
mat=np.mat(list)

#获取产品数量
jnum=mat.shape[0]

#索引
#集装箱任务
model.J=Set(initialize=[j for j in range(9)])
#时间
model.T=Set(initialize=[t for t in range(120)])
#场桥
model.Q=Set(initialize=[q for q in range(2)])
#集卡
model.N=Set(initialize=[n for n in range(3)])
#堆场横坐标
model.L1X=Set(initialize=[l1x for l1x in range(6)])
#堆场纵坐标
model.L1Y=Set(initialize=[l1y for l1y in range(5)])
#列车
model.I=Set(initialize=[i for i in range(4)])
#数据参数

#堆场横坐标
l1xaxis={}
for h in range(6):
    l1xaxis[h]=int(h+1)
model.l1x1=Param(model.L1X, initialize = l1xaxis)
#堆场纵坐标
l1yaxis={}
for h in range(5):
    l1yaxis[h]=int(h+1)
model.l1y1=Param(model.L1Y, initialize = l1yaxis)


#集装箱堆场位置
pai_data={(1,2,3):1,(2,4,2):1,(3,5,1):1,(4,3,0):1,(5,5,4):1}
model.pai = Var(model.J, model.L1X, model.L1Y, within=Binary) 
#集卡进场时间
pickup_time={(0,2):1,(1,6):1,(2,15):1}
model.pt=Param(model.N, model.T,initialize=pickup_time, default = 0)
#集卡进场坐标
pickup_location={(0,1):1,(1,4):1,(2,3):1}
model.pl=Param(model.N, model.L1X,initialize=pickup_location, default = 0)
#列车容量限制
train_capacity={(1):2,(2):1}
model.tc=Param(model.I,initialize=train_capacity, default = 0)
#列车安全时间
u=10
#场桥的提箱时间
w=3
#场桥移动一个平面单位距离的时间
v=2
#无穷大常数
M=1000
#决策变量
#列车的到站时间
model.a=Var(model.I,model.T,within=Binary)
#列车的离站时间
model.d=Var(model.I,model.T,within=Binary)
#列车的到离站顺序
model.k=Var(model.I,model.I,within=Binary)
#场桥处理集装箱任务的开始时间
model.x=Var(model.Q,model.J,model.T,within=Binary)
#场桥处理集装箱任务的结束时间
model.f=Var(model.Q,model.J,model.T,within=Binary)
#集卡离开港站的时间
model.o=Var(model.N,model.T,within=Binary)
#场桥处理集装箱任务的顺序
model.h=Var(model.Q,model.J,model.J,within=Binary)
#集装箱任务的运载位置
model.rou=Var(model.J,model.L1X,model.L1Y,within=Binary)
#场桥处理集装箱任务若对接堆场，值为1
model.s=Var(model.J,within=Binary)
#场桥处理集装箱任务若对接集卡，值为1
model.p=Var(model.J,model.N,within=Binary, initialize = 0)
#表示暂存集装箱与映射集装箱的关系，若该值为1，表示集装箱需要暂存在堆场中且映射集装箱被激活
model.gamma=Var(model.J,model.J,within=Binary)
#表示两个集装箱任务之间存在路径关系
model.m=Var(model.J,model.J,within=Binary)
#场桥处理集装箱任务若对接列车，值为1
model.tra=Var(model.J,model.I,within=Binary,initialize = 0)
# 场桥虚拟结束时间最大值
model.max_virtual_end = Var(within=NonNegativeReals)  
# 实际任务处理时间总和
model.total_processing = Var(within=NonNegativeReals)  

model.total_train = Var(within=NonNegativeReals)  

model.total_pickup = Var(within=NonNegativeReals)

model.total_store = Var(within=NonNegativeReals)
#辅助变量，用于线性化绝对值
model.z1 = Var(model.J, model.J, within=NonNegativeReals)
model.z2 = Var(model.J, model.J, within=NonNegativeReals)
model.z3 = Var(model.J, within=NonNegativeReals)
model.z4 = Var(model.J, within=NonNegativeReals)

#目标函数 
#集装箱滞留时间+列车的滞留时间
valid_J = [j for j in model.J if j not in {0,8}]

model.obj = Objective(
    expr = model.total_train + model.total_processing+model.total_pickup+model.total_store,
    sense = minimize
)

model.total_processing_con = Constraint(
    expr = model.total_processing == sum(
        sum(model.f[q,j,t]*(t+1) for q in model.Q for t in model.T) - 
        sum(model.x[q,j,t]*(t+1) for q in model.Q for t in model.T)
        for j in valid_J
    )
)

model.total_train_con = Constraint(
    expr = model.total_train == 
        sum([model.d[i,t]*(t+1) if i==3 else 0 for i in model.I for t in model.T ])   
)

model.total_pickup_con = Constraint(
    expr = model.total_pickup == sum(  # 集卡时间差
        sum(model.o[n,t]*(t+1) for t in model.T) - 
        sum(model.pt[n,t]*(t+1) for t in model.T)
        for n in model.N
    )
)

model.total_store_con = Constraint(
    expr = model.total_store == sum(model.x[q,6,t]*(t+1) for q in model.Q for t in model.T) - sum(model.f[q,4,t]*(t+1) for q in model.Q for t in model.T)
    + sum(model.x[q,7,t]*(t+1) for q in model.Q for t in model.T) - sum(model.f[q,5,t]*(t+1) for q in model.Q for t in model.T)\
        +sum(model.x[q,1,t]*(t+1) for q in model.Q for t in model.T) \
        +sum(model.x[q,2,t]*(t+1) for q in model.Q for t in model.T)\
        +sum(model.x[q,3,t]*(t+1) for q in model.Q for t in model.T)\
)
#约束
#固定堆场任务与集卡携带集装箱任务的初始位置
def pai_fixed_constraint(model, j, h1, h2):   
    if j in {1,2,3,4,5}:
        return model.pai[j, h1, h2] == pai_data.get((j,h1,h2), 0)
    else:
        return Constraint.Skip
model.pai_fixed = Constraint(model.J, model.L1X, model.L1Y, rule=pai_fixed_constraint)
#一个集装箱同时只能被一个场桥处理
def cons1(model,j):
    if j!=0 and j!=8:
      return sum([model.x[q,j,t] for q in model.Q for t in model.T]) ==1
    else:
      return Constraint.Skip
model.con1 = Constraint(model.J,rule= cons1)
def cons2(model,j):
    if j!=0 and j!=8:
      return sum([model.f[q,j,t] for q in model.Q for t in model.T]) ==1 
    else:
      return Constraint.Skip
model.con2 = Constraint(model.J,rule= cons2)
#每个集装箱后需跟随一个集装箱任务
def cons3(model,j):
    if j!=0 and j!=8:
        return sum([model.h[q,j,j1] for q in model.Q for j1 in model.J -{j}]) ==1
    else:
        return Constraint.Skip
model.con3 = Constraint(model.J,rule= cons3)
#每个集装箱前需跟随一个集装箱任务
def cons4(model,j):
    if j!=0 and j!=8:
        return sum([model.h[q,j2,j] for q in model.Q for j2 in model.J -{j}]) ==1
    else:
        return Constraint.Skip
model.con4 = Constraint(model.J,rule= cons4)
#虚拟集装箱任务首，前无集装箱任务，后有集装箱任务
def cons5(model, q):
    return sum(model.h[q, 0, j1] for j1 in model.J if j1 != 0 and j1 != 8) == 1
model.con5 = Constraint(model.Q, rule=cons5)

def cons6(model,q,j):
    if j==0:
        return sum([model.h[q,j2,j] for j2 in model.J -{j}]) ==0
    else:
        return Constraint.Skip
model.con6 = Constraint(model.Q,model.J,rule= cons6)
#虚拟集装箱任务首，与虚拟集装箱末不能相连
def cons7(model, q):
    return model.h[q, 0,8] == 0
model.con7 = Constraint(model.Q, rule=cons7)
#虚拟集装箱任务末，前有集装箱任务，后无集装箱任务
def cons8(model,q,j):
    if j==8:
        return sum([model.h[q,j,j1] for j1 in model.J -{j}]) ==0
    else:
        return Constraint.Skip
model.con8 = Constraint(model.Q,model.J,rule= cons8)

def cons9(model, q):
    return sum(model.h[q, j2, 8] for j2 in model.J if j2 != 0 and j2 != 8) == 1
model.con9 = Constraint(model.Q, rule=cons9)
#虚拟集装箱任务首，处理时间首末为0
def cons10(model,q,j,t):
    if j==0 and t==0:
        return model.x[q,j,t] ==1    
    else:
        return Constraint.Skip
model.con10 = Constraint(model.Q,model.J,model.T,rule= cons10)
def cons11(model,q,j,t):
    if j==0 and t!=0:
        return model.x[q,j,t] ==0
    else:
        return Constraint.Skip
model.con11 = Constraint(model.Q,model.J,model.T,rule= cons11)

def cons12(model,q,j,t):
    if j==0 and t==0:
        return model.f[q,j,t] ==1   
    else:
        return Constraint.Skip
model.con12 = Constraint(model.Q,model.J,model.T,rule= cons12)
def cons13(model,q,j,t):
    if j==0 and t!=0:
        return model.f[q,j,t] ==0
    else:
        return Constraint.Skip
model.con13 = Constraint(model.Q,model.J,model.T,rule= cons13)
#虚拟集装箱任务末，处理时间一致
def cons14(model,q,j):
    if j==8:
        return sum([model.x[q,j,t]*(t+1) for t in model.T])==sum([model.f[q,j,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip
model.con14 = Constraint(model.Q,model.J,rule= cons14)
def cons15(model,q,j):
    if j==8:
        return sum([model.x[q,j,t]for t in model.T]) ==1
    else:
        return Constraint.Skip
model.con15 = Constraint(model.Q,model.J,rule= cons15)
def cons16(model,q,j):
    if j==8:
        return sum([model.f[q,j,t]for t in model.T]) ==1
    else:
        return Constraint.Skip
model.con16 = Constraint(model.Q,model.J,rule= cons16)
#线性化cons12绝对值
def z1_constraint1_rule(model,j1, j2):
    return model.z1[j1, j2] >= sum(model.pai[j2, h1, h2] * model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y) - \
                                  sum(model.rou[j1, h3, h4] * model.l1x1[h3] for h3 in model.L1X for h4 in model.L1Y)
model.z1_constraint1 = Constraint(model.J, model.J, rule=z1_constraint1_rule)


def z1_constraint2_rule(model, j1, j2):
    return model.z1[j1, j2] >= sum(model.rou[j1, h3, h4] * model.l1x1[h3] for h3 in model.L1X for h4 in model.L1Y) - \
                                  sum(model.pai[j2, h1, h2] * model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y)
model.z1_constraint2 = Constraint(model.J, model.J, rule=z1_constraint2_rule)


def z2_constraint1_rule(model, j1, j2):
    return model.z2[j1, j2] >= sum(model.pai[j2, h1, h2] * model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y) - sum(model.rou[j1,h3,h4]*model.l1y1[h4] for h3 in model.L1X for h4 in model.L1Y)
model.z2_constraint1 = Constraint(model.J, model.J, rule=z2_constraint1_rule)


def z2_constraint2_rule(model, j1, j2):
    return model.z2[j1, j2] >= sum(model.rou[j1,h3,h4]*model.l1y1[h4] for h3 in model.L1X for h4 in model.L1Y) - sum(model.pai[j2, h1, h2] * model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y)
model.z2_constraint2 = Constraint(model.J, model.J, rule=z2_constraint2_rule)

#紧后处理的集装箱任务时间要晚于前一个集装箱任务时间
def cons17(model, q, j1, j2):
    if j1 != j2 and {j1, j2}.isdisjoint({0,8,6,7}):
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2])  >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T) + model.z1[j1, j2]+model.z2[j1, j2]
    else:
        return Constraint.Skip
model.con17 = Constraint(model.Q,model.J,model.J,rule= cons17)

def cons17_a(model, q, j1, j2,i):
    if j1 != j2 and {j1, j2}.isdisjoint({0,8,6,7}) and 1<=i<=2:
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (2 - model.h[q, j1, j2]-model.tra[j2, i]) >= \
               sum([model.a[i,t]*(t+1) for t in model.T]) # 新增列车时间约束
    else:
        return Constraint.Skip
model.con17_a = Constraint(model.Q,model.J,model.J,model.I,rule= cons17_a)

def cons17_1(model,q, j1, j2):
    if j1 != j2 and 6<=j2<=7 and {j1}.isdisjoint({0,8}):
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) +M*(1-model.gamma[j2-2,j2]) >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T) + model.z1[j1, j2]+model.z2[j1, j2]
    else:
        return Constraint.Skip
model.con17_1 = Constraint(model.Q,model.J,model.J,rule= cons17_1)

def cons17_2(model,q, j1, j2):
    if j1 != j2 and 6<=j1<=7 and {j2}.isdisjoint({0,8}):
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) +M*(1-model.gamma[j1-2,j1]) >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T) + model.z1[j1, j2]+model.z2[j1, j2]
    else:
        return Constraint.Skip
model.con17_2 = Constraint(model.Q,model.J,model.J,rule= cons17_2)

def cons17_3(model,q, j1, j2):
    if j1 != j2 and 6<=j1<=7 and {j2}.isdisjoint({0,8}):
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) +M*model.gamma[j1-2,j1]>= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T) 
    else:
        return Constraint.Skip
model.con17_3 = Constraint(model.Q,model.J,model.J,rule= cons17_3)

def cons17_4(model, q, j1, j2):
    if {j1,j2} == {6,7}:
        return model.h[q,j1,j2] + model.h[q,j2,j1] <= 1
    return Constraint.Skip
model.con17_4 = Constraint(model.Q, model.J, model.J, rule=cons17_4)

def cons17_5(model,q, j1, j2):
    if j1 != j2 and 6<=j2<=7 and {j1}.isdisjoint({0,8}):
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) +M*model.gamma[j2-2,j2] >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T)
    else:
        return Constraint.Skip
model.con17_5 = Constraint(model.Q,model.J,model.J,rule= cons17_5)

#线性化cons13绝对值
def z3_constraint1_rule(model, j):
    return model.z3[j] >= sum(model.pai[j, h1, h2] * model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y) - \
                             sum(model.rou[j, h3, h4] * model.l1x1[h3] for h3 in model.L1X for h4 in model.L1Y)
model.z3_constraint1 = Constraint(model.J, rule=z3_constraint1_rule)

def z3_constraint2_rule(model,j):
    return model.z3[j] >= sum(model.rou[j, h3, h4] * model.l1x1[h3] for h3 in model.L1X for h4 in model.L1Y) - \
                             sum(model.pai[j, h1, h2] * model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y)
model.z3_constraint2 = Constraint(model.J, rule=z3_constraint2_rule)

def z4_constraint1_rule(model, j):
    return model.z4[j] >= sum(model.pai[j, h1, h2] * model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y) - sum(model.rou[j,h3,h4]*model.l1y1[h4] for h3 in model.L1X for h4 in model.L1Y)
model.z4_constraint1 = Constraint(model.J, rule=z4_constraint1_rule)

def z4_constraint2_rule(model, j):
    return model.z4[j] >= sum(model.rou[j,h3,h4]*model.l1y1[h4] for h3 in model.L1X for h4 in model.L1Y) - sum(model.pai[j, h1, h2] * model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y)
model.z4_constraint2 = Constraint(model.J, rule=z4_constraint2_rule)
#同一任务任务结束为任务开始加运输时间
def cons18(model, q, j):
    if j != 0 and j != 8 and j!=6 and j!=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) + model.z3[j] + model.z4[j]  <= \
               sum(model.f[q, j, t] * (t+1) for t in model.T) + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))
    else:
        return Constraint.Skip
model.con18 = Constraint(model.Q, model.J, rule=cons18)

def cons18_a(model, q, j):
    if j != 0 and j != 8 and j!=6 and j!=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) + model.z3[j] + model.z4[j] + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))  >= \
               sum(model.f[q, j, t] * (t+1) for t in model.T)
    else:
        return Constraint.Skip
model.con18_a = Constraint(model.Q, model.J, rule=cons18_a)
def cons18_1(model, q, j):
    if 6<=j<=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) + model.z3[j] + model.z4[j]  <= \
               sum(model.f[q, j, t] * (t+1) for t in model.T) + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))+M*(1-model.gamma[j-2,j])
    else:
        return Constraint.Skip
model.con18_1 = Constraint(model.Q, model.J, rule=cons18_1)

def cons18_1_a(model, q, j):
    if 6<=j<=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) + model.z3[j] + model.z4[j] + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))+M*(1-model.gamma[j-2,j]) >= \
               sum(model.f[q, j, t] * (t+1) for t in model.T) 
    else:
        return Constraint.Skip
model.con18_1_a = Constraint(model.Q, model.J, rule=cons18_1_a)
def cons18_2(model, q, j):
    if 6<=j<=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) <= \
               sum(model.f[q, j, t] * (t+1) for t in model.T) + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))+M*model.gamma[j-2,j]
    else:
        return Constraint.Skip
model.con18_2 = Constraint(model.Q, model.J, rule=cons18_2)

def cons18_3(model, q, j):
    if 6<=j<=7:
        return sum(model.x[q, j, t] * (t+1) for t in model.T) + M*(1 - sum(model.h[q,j,j1] for j1 in model.J - {j}))+M*model.gamma[j-2,j] >= \
               sum(model.f[q, j, t] * (t+1) for t in model.T)
    else:
        return Constraint.Skip
model.con18_3 = Constraint(model.Q, model.J, rule=cons18_3)

def cons18_4(model, q, j):
        return sum(model.x[q, j, t] * (t+1) for t in model.T) <= \
               sum(model.f[q, j, t] * (t+1) for t in model.T)
model.con18_4= Constraint(model.Q, model.J, rule=cons18_4)
#同一集装箱任务的前任务和后任务必须被同一个场桥处理
def cons19(model,q,j):
    if j!=0 and j!=8:
        return sum([model.h[q,j,j1] for j1 in model.J -{j}]) == sum([model.h[q,j2,j] for j2 in model.J -{j}])
    else:
        return Constraint.Skip
model.con19 = Constraint(model.Q,model.J,rule= cons19)
#虚拟集装箱首衔接规则
def cons20(model,q,j1,j2):
    if j1==0 and j2!=8:
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T)
    else:
        return Constraint.Skip
model.con20 = Constraint(model.Q,model.J,model.J,rule= cons20)
#虚拟集装箱末衔接规则
def cons21(model,q,j1,j2):
    if j2==8 and j1!=0:
        return sum(model.x[q, j2, t] * (t+1) for t in model.T) + M * (1 - model.h[q, j1, j2]) >= \
               sum(model.f[q, j1, t] * (t+1) for t in model.T)
    else:
        return Constraint.Skip
model.con21 = Constraint(model.Q,model.J,model.J,rule= cons21)
#所有集装箱分配至多一个目标箱位
def cons22(model,j):
    if j != 0 and j != 8:
      return sum([model.rou[j,l2x,l2y] for l2x in model.L1X for l2y in model.L1Y])==1
    else:
      return Constraint.Skip
model.con22 = Constraint(model.J,rule= cons22)
#所有箱位分配至多一个集装箱
def cons23(model,l2x,l2y):
      return sum([model.rou[j,l2x,l2y] for j in model.J-{0,8}])<=1
model.con23 = Constraint(model.L1X,model.L1Y,rule= cons23)
#集装箱任务自己不能是自己的后续任务
def cons24(model,q,j1,j2):
    if j1==j2:
        return model.h[q,j1,j2]==0
    else:
        return Constraint.Skip
model.con24 = Constraint(model.Q,model.J,model.J,rule= cons24)
#进口集装箱任务的转运方向
def cons25(model,j):
    if j==4:     
        return sum(model.tra[j,i] for i in model.I-{0,3})+model.s[j]== 1
    else:
        return Constraint.Skip
model.con25 = Constraint(model.J,rule= cons25)

def cons25_1(model,j):
    if j==6:     
        return sum(model.tra[j,i] for i in model.I-{0,3})==model.s[j-2]
    else:
        return Constraint.Skip
model.con25_1 = Constraint(model.J,rule= cons25_1)

def cons25_2(model,j):
    if 1<=j<=2:     
        return sum(model.tra[j,i] for i in model.I-{0,3})==1
    else:
        return Constraint.Skip
model.con25_2 = Constraint(model.J,rule= cons25_2)
#出口集装箱任务的转运方向
def cons25_3(model,j):
    if j==5:
        return sum(model.p[j,n]for n in model.N)+model.s[j]==1
    else:
        return Constraint.Skip
model.con25_3 = Constraint(model.J,rule= cons25_3)

def cons25_4(model,j):
    if j==7:
        return sum(model.p[j,n]for n in model.N)==model.s[j-2]
    else:
        return Constraint.Skip
model.con25_4 = Constraint(model.J,rule= cons25_4)

def cons25_5(model,j):
    if j==3:     
        return sum(model.p[j,n] for n in model.N)==1
    else:
        return Constraint.Skip
model.con25_5 = Constraint(model.J,rule= cons25_5)
#若集装箱需要堆场，则映射集装箱任务被激活
def cons26(model,j):
    if 6<=j<=7:
        return model.gamma[j-2,j]==model.s[j-2]
    else:
        return Constraint.Skip
model.con26 = Constraint(model.J,rule= cons26)
#映射集装箱箱位指派范围
def cons27(model,j,h1,h2):
    if 6<=j<=7:
        return model.pai[j,h1,h2]==model.rou[j-2,h1,h2]
    else:
        return Constraint.Skip
model.con27 = Constraint(model.J,model.L1X,model.L1Y,rule= cons27)
#直装集装箱的箱位指派范围
def cons28(model,j):
    if 1<=j<=2: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])==5
    else:
        return Constraint.Skip
model.con28 = Constraint(model.J,rule= cons28)

def cons28_1(model,j):
    if j==3: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])==1
    else:
        return Constraint.Skip
model.con28_1 = Constraint(model.J,rule= cons28_1)

def cons28_2(model,j,n):
    if j==3 or j==5 or j==7: 
        return sum([model.rou[j,h1,h2]*model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y])+M*(1-model.p[j,n])>=sum([model.pl[n,h3]*model.l1x1[h3] for h3 in model.L1X])
    else:
        return Constraint.Skip
model.con28_2 = Constraint(model.J,model.N,rule= cons28_2)

def cons28_3(model,j,n):
    if j==3 or j==5 or j==7: 
        return sum([model.rou[j,h1,h2]*model.l1x1[h1] for h1 in model.L1X for h2 in model.L1Y])<=sum([model.pl[n,h3]*model.l1x1[h3] for h3 in model.L1X])+M*(1-model.p[j,n])
    else:
        return Constraint.Skip
model.con28_3 = Constraint(model.J,model.N,rule= cons28_3)
#进出口箱暂存箱位指派范围
def cons30(model,j):
    if 4<=j<=5:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])+\
            M*(1-model.s[j])>=2
    else:
        return Constraint.Skip
model.con30 = Constraint(model.J,rule= cons30)

def cons31(model,j):
    if 4<=j<=5:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])<=4+\
            M*(1-model.s[j])
    else:
        return Constraint.Skip
model.con31 = Constraint(model.J,rule= cons31)
#映射集装箱时间约束
def cons32(model,q,j):
    if 6<=j<=7:
        return sum([model.x[q,j,t]*(t+1) for t in model.T])>=sum([model.f[q,j-2,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip
model.con32 = Constraint(model.Q,model.J,rule= cons32)
#进口箱直装箱位指派范围
def cons33(model,j):
    if j==4:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])+\
            M*(1-sum(model.tra[j,i]for i in model.I))>=5
    else:
        return Constraint.Skip
model.con33 = Constraint(model.J,rule= cons33)

def cons34(model,j):
    if j==4:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])<=5+\
            M*(1-sum(model.tra[j,i]for i in model.I))
    else:
        return Constraint.Skip
model.con34 = Constraint(model.J,rule= cons34)
#出口箱直装箱位指派范围
def cons33_1(model,j):
    if j==5:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])+\
            M*(1-sum(model.p[j,n]for n in model.N))>=1
    else:
        return Constraint.Skip
model.con33_1 = Constraint(model.J,rule= cons33_1)

def cons34_1(model,j):
    if j==5:
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])\
            <=1+M*(1-sum(model.p[j,n]for n in model.N))
    else:
        return Constraint.Skip
model.con34_1 = Constraint(model.J,rule= cons34_1)

#映射集装箱(进口)被激活时的箱位指派范围
def cons36(model,j):
    if j==6: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])+M*(1-model.gamma[j-2,j])>=5
    else:
        return Constraint.Skip
model.con36 = Constraint(model.J,rule= cons36)

def cons37(model,j):
    if j==6: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])<=5+M*(1-model.gamma[j-2,j])
    else:
        return Constraint.Skip
model.con37 = Constraint(model.J,rule= cons37)
#映射集装箱(出口)被激活时的箱位指派范围
def cons36_1(model,j):
    if j==7: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])+M*(1-model.gamma[j-2,j])>=1
    else:
        return Constraint.Skip
model.con36_1 = Constraint(model.J,rule= cons36_1)

def cons37_1(model,j):
    if j==7: 
        return sum([model.rou[j,h1,h2]*model.l1y1[h2] for h1 in model.L1X for h2 in model.L1Y])<=1+M*(1-model.gamma[j-2,j])
    else:
        return Constraint.Skip
model.con37_1 = Constraint(model.J,rule= cons37_1)


#集卡调度约束，表示每个只能接受一个任务
def cons40(model,n):
    return sum([model.p[j,n] if 3<=j<=5 or j==7 else 0 for j in model.J])==1
model.con40 = Constraint(model.N,rule= cons40)
#集卡调度约束，表示每个任务只能被一辆集卡运输
def cons41(model,j):
   if 3<=j<=5 or j==7:
      return sum([model.p[j,n]for n in model.N])<=1
   else:
      return Constraint.Skip
model.con41 = Constraint(model.J,rule= cons41)
#如果场桥与某场桥对接，则需等待集卡到场
def cons42(model,j,n):
    if 3<=j<=5 or j==7:
        return sum([model.x[q,j,t]*(t+1) for t in model.T for q in model.Q])+M*(1-model.p[j,n])>=sum([model.pt[n,t]*(t+1) for t in model.T])
    else:
       return Constraint.Skip
model.con42 = Constraint(model.J,model.N,rule= cons42)

def cons43(model,j,n):
     if j==3 or j==5 or j==7:
         return sum([model.o[n,t]*(t+1) for t in model.T])+M*(1-model.p[j,n])>=sum([model.f[q,j,t]*(t+1) for t in model.T for q in model.Q])
     else:
        return Constraint.Skip
model.con43 = Constraint(model.J,model.N,rule= cons43)

def cons43_1(model,j,n):
     if j==4:
         return sum([model.o[n,t]*(t+1) for t in model.T])+M*(1-model.p[j,n])>=sum([model.x[q,j,t]*(t+1) for t in model.T for q in model.Q])
     else:
        return Constraint.Skip
model.con43_1 = Constraint(model.J,model.N,rule= cons43_1)

def cons43_2(model,n):
         return sum([model.o[n,t] for t in model.T])==1
model.con43_2 = Constraint(model.N,rule= cons43_2)

def cons43_3(model,n):
         return sum([model.o[n,t]*(t+1) for t in model.T])>=sum([model.pt[n,t]*(t+1) for t in model.T])
model.con43_3 = Constraint(model.N,rule= cons43_3)
#初始携带集装箱的集卡，所带集装箱必须与任意场桥衔接
def cons44(model,j,n):
    if j==4 and n==0:
        return model.p[j,n]==1
    else:
       return Constraint.Skip
model.con44 = Constraint(model.J,model.N,rule= cons44)
#列车只能进出港一次
def cons45(model,i):
    return sum([model.a[i,t] for t in model.T]) ==1 
model.con45 = Constraint(model.I,rule= cons45)

def cons46(model,i):
    return sum([model.d[i,t] for t in model.T]) ==1 
model.con46 = Constraint(model.I,rule= cons46)
#每辆列车后需跟随一辆列车
def cons47(model,i):
    if i!=0 and i!=3:
        return sum([model.k[i,i1] for i1 in model.I -{i}]) ==1
    else:
        return Constraint.Skip
model.con47 = Constraint(model.I,rule= cons47)
#每辆列车前需跟随一辆列车
def cons48(model,i):
    if i!=0 and i!=3:
        return sum([model.k[i2,i] for i2 in model.I -{i}]) ==1
    else:
        return Constraint.Skip
model.con48 = Constraint(model.I,rule= cons48)
#虚拟列车首，前无列车，后有列车
def cons49(model,i):
    if i==0:
        return sum([model.k[i,i1] for i1 in model.I -{i}]) ==1
    else:
        return Constraint.Skip
model.con49 = Constraint(model.I,rule= cons49)

def cons50(model,i):
    if i==0:
        return sum([model.k[i2,i] for i2 in model.I -{i}]) ==0
    else:
        return Constraint.Skip
model.con50 = Constraint(model.I,rule= cons50)
#虚拟列车末，前有列车，后无列车
def cons51(model,i):
    if i==3:
        return sum([model.k[i,i1] for i1 in model.I -{i}]) ==0
    else:
        return Constraint.Skip
model.con51 = Constraint(model.I,rule= cons51)

def cons52(model,i):
    if i==3:
        return sum([model.k[i2,i] for i2 in model.I -{i}]) ==1
    else:
        return Constraint.Skip
model.con52 = Constraint(model.I,rule= cons52)
#虚拟列车首，到离港时间为0
def cons53(model,i,t):
    if i==0 and t==0:
        return model.a[i,t] ==1
    else:
        return Constraint.Skip
model.con53 = Constraint(model.I,model.T,rule= cons53)

def cons54(model,i,t):
    if i==0 and t==0:
        return model.d[i,t] ==1
    else:
        return Constraint.Skip
model.con54 = Constraint(model.I,model.T,rule= cons54)
#虚拟列车末，到离港时间一致
def cons55(model,i):
    if i==3:
        return sum([model.a[i,t]*(t+1) for t in model.T]) ==sum([model.d[i,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip
model.con55 = Constraint(model.I,rule= cons55)
#紧后到港的列车到港时间要晚于前一辆列车的离港时间，且满足列车相隔的最短安全时间
def cons56(model,i1,i2):
    if i1 not in {0,3} and i2 not in {0,3} and i1!=i2:
      return sum([model.a[i2,t]*(t+1) for t in model.T]) +M*(1-model.k[i1,i2])>=sum([model.d[i1,t]*(t+1) for t in model.T])+10
    else:
      return Constraint.Skip
model.con56 = Constraint(model.I,model.I,rule= cons56)
# 虚拟首列车离站时间等于下一真实列车的开始时间
def con56_virtual_start(model,i1,i2):  
    if i1 == 0 and i2 in {1,2}:
        return sum(model.d[i1,t]*(t+1) for t in model.T)  <= \
               sum(model.a[i2,t]*(t+1) for t in model.T)+ M*(1-model.k[i1,i2])
    else:
        return Constraint.Skip
model.con56_vs = Constraint(model.I,model.I,rule=con56_virtual_start)
# 虚拟末列车到站时间等于上一真实列车的结束时间 
def con56_virtual_end(model,i1,i2):
    if i2 == 3 and i1 in {1,2}:
        return sum(model.a[i2,t]*(t+1) for t in model.T) + M*(1-model.k[i1,i2])>= \
               sum(model.d[i1,t]*(t+1) for t in model.T) 
    else:
        return Constraint.Skip
model.con56_ve = Constraint(model.I,model.I,rule=con56_virtual_end)
#离港时间等于到港时间加装卸时间
def cons57(model,j,i):
    if  j!=0 and j!=8 and i!=0 and i!=3:
       return sum([model.f[q,j,t]*(t+1) for t in model.T for q in model.Q]) <=sum([model.d[i,t]*(t+1) for t in model.T])+M*(1-model.tra[j,i])
    else:
       return Constraint.Skip
model.con57 = Constraint(model.J,model.I,rule= cons57)

def cons57_1(model,i):
       return sum([model.a[i,t]*(t+1) for t in model.T]) <=sum([model.d[i,t]*(t+1) for t in model.T])
model.con57_1 = Constraint(model.I,rule= cons57_1)

#每个集装箱任务只能装上一辆列车
def cons58(model,j):
    if 1<=j<=2 or j==4:
        return sum([model.tra[j,i]for i in model.I])==1
    else:
      return Constraint.Skip
model.con58 = Constraint(model.I,rule= cons58)
#集装箱任务只有在列车进站时才能开始
def cons59(model,j,i):
    if 1<=j<=2 or j==4 or j==6 and 1<=i<=2:
        return sum([model.x[q,j,t]*(t+1) for t in model.T for q in model.Q])+M*(1-model.tra[j,i])>=sum([model.a[i,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip
model.con59 = Constraint(model.J,model.I,rule= cons59)   
# 下界约束
def cons60_1(model,j,i):  
    if j==5 and i==1:
        return sum([model.x[q,j,t]*(t+1) for t in model.T for q in model.Q]) >= sum([model.a[i,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip
#上界约束
def cons60_2(model,j,i):  
    if j==5 and i==1:
        return sum([model.x[q,j,t]*(t+1) for t in model.T for q in model.Q]) <= sum([model.d[i,t]*(t+1) for t in model.T])
    else:
        return Constraint.Skip

# 在模型中将两个约束分开注册
model.con60_1 = Constraint(model.J,model.I,rule= cons60_1)
model.con60_2 = Constraint(model.J,model.I,rule= cons60_2)
#列车承载集装箱应满足容量约束
def cons61(model,i):
    if i!=0 and i!=3:
        return sum([model.tra[j,i]for j in model.J])==model.tc[i]
    else:
        return Constraint.Skip
model.con61=Constraint(model.I,rule= cons61)
# 如果j选择了任务4的初始位置，则其开始时间必须晚于任务4的开始时间
def cons62(model, j, h1, h2):
    if j not in {0,5,8} and h1==5 and h2==4:
        return sum(model.x[q,j,t]*(t+1) for q in model.Q for t in model.T) >= \
               sum(model.x[q,4,t]*(t+1) for q in model.Q for t in model.T) - \
               M*(1 - model.rou[j,h1,h2])
    return Constraint.Skip
model.con62 = Constraint(model.J, model.L1X, model.L1Y, rule=cons62)


result = SolverFactory('gurobi').solve(model, tee=True,options={
                                      
                                         
                                     })

if result.solver.termination_condition == TerminationCondition.optimal:
    print(f"实际任务处理时间总和: {value(model.total_processing)}")
    print(f"列车停留时间总和: {value(model.total_train)}") 
    print(f"集卡停留时间总和: {value(model.total_pickup)}") 
    print(f"集装箱滞留时间总和: {value(model.total_store)}") 
    print(f"综合目标值: {value(model.obj)}")
else:
    print("No feasible solution found.")


for q in model.Q:
        for j in model.J:
            for t in model.T:
                if value(model.x[q, j, t]) == 1:
                    print(f"model.x[{q}, {j}, {t}] = 1")

    # 提取 model.f 值为 1 的结果
print("\nmodel.f 值为 1 的结果:")
for q in model.Q:
    for j in model.J:
        for t in model.T:
            if value(model.f[q, j, t]) == 1:
                print(f"model.f[{q}, {j}, {t}] = 1")

    # 提取 model.rou 值为 1 的结果

for q in model.Q:
        for j1 in model.J:
            for j2 in model.J:
                if value(model.h[q, j1, j2]) == 1:
                    print(f"model.h[{q}, {j1}, {j2}] = 1")
                    
for j in model.J:
        for l1x in model.L1X:
            for l1y in model.L1Y:
                if value(model.pai[j,l1x,l1y]) == 1:
                    print(f"model.pai[{j}, {l1x}, {l1y}] = 1")

for j in model.J:
        for l1x in model.L1X:
            for l1y in model.L1Y:
                if value(model.rou[j,l1x,l1y]) == 1:
                    print(f"model.rou[{j}, {l1x}, {l1y}] = 1")

for i in model.I:
    for t in model.T:
        if value(model.a[i, t]) == 1:
            print(f"model.a[{i}, {t}] = 1")
            
for i in model.I:
    for t in model.T:
        if value(model.d[i, t]) == 1:
            print(f"model.d[{i}, {t}] = 1")
            
for j in model.J:
    for i in model.I:
        if value(model.tra[j, i]) == 1:
            print(f"model.tra[{j}, {i}] = 1")
for j in model.J:
    for n in model.N:
        if value(model.p[j, n]) == 1:
            print(f"model.p[{j}, {n}] = 1")
for n in model.N:
    for t in model.T:
        if value(model.o[n, t]) == 1:
            print(f"model.o[{n}, {t}] = 1")
#model.pprint()
#model.display()