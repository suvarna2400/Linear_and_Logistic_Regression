#!/usr/bin/env python
# coding: utf-8

# In[4]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
import pypandoc


# In[2]:


df = pd.read_csv("canada_per_capita_income.csv")
df.head(5)


# In[3]:


get_ipython().run_line_magic('matplotlib', 'inline')


# In[5]:


plt.xlabel("year")
plt.ylabel("Canada-Per capita income($)")
plt.scatter(df.year, df.per_capita_income, marker = '.', color = "red")


# ## Model is created here

# In[35]:


reg = linear_model.LinearRegression()
reg.fit(df[['year']], df.per_capita_income)


# In the above line x parameter is expecting an 2d array with single column so [[]] is used
# 

# reg.fit() ---> Training the data with the available pts using LR

# In[22]:


reg.coef_


# In[27]:


reg.intercept_


# ### y = m*x + c 
# 

# In[31]:


828.46507522*2020 + (-1632210.7578554575)


# ### The above code is same as

# In[41]:


reg.predict([[2020]])


# In[42]:


get_ipython().run_line_magic('matplotlib', 'inline')
plt.xlabel("year", fontsize = 12)
plt.ylabel("Canada-Per capita income($)", fontsize = 12)
plt.scatter(df.year, df.per_capita_income, marker = '.', color = "red")
plt.plot(df.year, reg.predict(df[['year']]), color = "blue")


# In[ ]:




