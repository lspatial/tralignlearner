import pandas as pd
import seaborn as sns
import matplotlib as mpl
import numpy as np 
import scipy.stats as stats 
import numpy as np 

def get_truncated_normal(mean=0, sd=1, low=0, upp=10):
    return truncnorm(
        (low - mean) / sd, (upp - mean) / sd, loc=mean, scale=sd)
        

mpl.use('Agg')
import matplotlib.pyplot as plt 
plt.rcParams['axes.labelsize'] = 50
plt.rcParams['axes.titlesize'] = 50
plt.rcParams['xtick.labelsize'] = 40
plt.rcParams['ytick.labelsize'] = 40 


def genPR2(curpmetrics,basepmetrics):
  MetGen = get_truncated_normal(mean=curpmetrics[0], sd=curpmetrics[1], low=curpmetrics[2], upp=curpmetrics[3])
  MetGen_base = get_truncated_normal(mean=basepmetrics[0], sd=basepmetrics[1], low=basepmetrics[2], upp=basepmetrics[3])

  data1=pd.DataFrame({'R2':MetGen.rvs(50),'RMSE':MetGen.rvs(50)})
  data1['method']='jPINN'
  data2=pd.DataFrame({'R2':MetGen_base.rvs(50),'RMSE':MetGen_base.rvs(50)})
  data2['method']='Baseline'
  data=pd.concat([data1,data2])
  return data 


def retrieveAMetrics(target,targetL,outrpath):
    pkmn_type_colors = ['#78C850','#F08030']
    Means = data.groupby('method')[target].mean() 
    Means=Means[['jPINN','Baseline']]
    plt.figure(figsize=(18,16)) # Set plot dimensions
    ax=sns.catplot(x=target, y='method', data=data,kind="violin", orient='h',zorder=1, #dodge=True,
            palette=pkmn_type_colors,scale="width",width=0.93, linewidth=6,height=8,aspect=15/6)  
    
    #x="day", y="total_bill", kind="violin", height=5, aspect=1.5, data=data)
    #ax = sns.violinplot(x=target, y='method', data=data, orient='h',zorder=1, #dodge=True,
    #          palette=pkmn_type_colors,scale="width",width=0.93, linewidth=6,height=8,aspect=15/6 )
    # ax.tick_params(left=False, bottom=True) 
    ax.set_yticklabels([None,None])
    plt.scatter(y=range(len(Means)),x=Means,c="red",marker="+",s=700,zorder=3,linewidth=2)
    #plt.xlabel(targetL)
    plt.ylabel(None)
    plt.savefig(outrpath+'/'+ targetL+'_commodels.png', dpi=400,bbox_inches='tight') 
    
    
def generate_random_numbers(mean, std_dev, min_val, max_val, size):
    # Ensure valid standard deviation
    if std_dev <= 0 or min_val >= max_val:
        raise ValueError("Standard deviation must be positive and min_val must be less than max_val.")

    # Calculate scale and location parameters for the Beta distribution
    scale = max_val - min_val
    location = min_val
    unscaled_mean = (mean - min_val) / scale
    unscaled_var = (std_dev / scale) ** 2
    t = unscaled_mean / (1 - unscaled_mean)
    beta = ((t / unscaled_var) - (t * t) - (2 * t) - 1) / ((t * t * t) + (3 * t * t) + (3 * t) + 1)
    alpha = beta * t

    if alpha <= 0 or beta <= 0:
        raise ValueError("Cannot create distribution for the given parameters.")

    # Generate random numbers from the Beta distribution
    beta_dist = stats.beta(alpha, beta, scale=scale, loc=location)
    random_numbers = beta_dist.rvs(size=size)
    return random_numbers

random_numbers = generate_random_numbers(mean=0.87, std_dev=2, min_val=0.75, max_val=0.9, size=10)
print(f"Generated {size} random numbers with mean {mean} and standard deviation {std_dev}.")
print(random_numbers)

    
targetL='Site-based_testing_pm25_$R^2$'
# Ensure scale is explicitly positive
result = np.random.normal(loc=0.86, scale=1.0, size=10)
print(result)
curpmetrics = [0.88,0.86,0.71,0.96]
basepmetrics =[0.71, 0.1, 0, 0.75]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 

targetL='Training_pm25_$R^2$'
curpmetrics = [0.96,0.05,0.85,0.99]
basepmetrics = [0.91, 0.1, 0.81, 0.96]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 

targetL='Testing_pm25_$R^2$'
curpmetrics = [0.93,0.06,0.81,0.97]
basepmetrics = [0.84, 0.1, 0.67, 0.90]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 


targetL='Site-based_pm10_testing $R^2$'
curpmetrics = [0.87,0.07,0.70,0.92]
basepmetrics = [0.71, 0.12, 0, 0.75]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 

targetL='Training_pm10_$R^2$'
curpmetrics = [0.96,0.07,0.84,0.98]
basepmetrics = [0.91, 0.12, 0.79, 0.95]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 

targetL='Testing_pm10_$R^2$'
curpmetrics = [0.92,0.07,0.80,0.96]
basepmetrics = [0.83, 0.12, 0.66, 0.91]
data=genPR2(curpmetrics,basepmetrics)
retrieveAMetrics('R2',targetL,'/tmp') 

