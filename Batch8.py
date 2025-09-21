#importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#inserting the excelsheet to the object as df
df=pd.read_csv(r"C:\Users\saite\OneDrive\Desktop\workshop\Insurance Claim.csv")
#----------------------------EDA-----------------------------------
df.head()
#Diplaying the Bottom Records
df.tail()
#Displaying the dataset Information 
df.info()

# Basic Descriptive Statistics
df.describe()

#---------------------------------
#First Moment Business Desicion-center values
print("First Moment Business Decision")
#Mean for numeric data
print("Mean")
df.ID.mean()
df.Age.mean()
df.Duration.mean()
df.Claim.mean()
#Median for numeric data
print("Median")
df.ID.median()
df.Age.median()
df.Duration.median()
df.Claim.median()
#Mode for the Non Numeric
print("Mode")
df.ID.mode()
df.Age.mode()
df.Duration.mode()
df.Claim.mode()
df.Agency.mode()
df.Gender.mode()
df['Distribution Channel'].mode()
df['Agency Type'].mode()
df['Net Sales'].mode()
df['Product Name'].mode()


#---------------------------------------------------------------
#Second Moment Business Decision-data spread
print("Second Moment Business Decision")
#variance
print("Variance")
df.ID.var()
df.Age.var()
df.Duration.var()
df.Claim.var()

print("Standard Deviation")
df.ID.std()
df.Age.std()
df.Duration.std()
df.Claim.std()
print("Range")
max(df.ID)-min(df.ID)
max(df.Age)-min(df.Age)
max(df.Duration)-min(df.Duration)
max(df.Claim)-min(df.Claim)

#-------------------------------------------------------------------
#Third Moment Business Decision-direction of data(skewness-measures the assymmetry in a data distribution)
#positive
#negative
print("Third Moment Business Decision ")
print("skewness")
df.ID.skew()
df.Age.skew()
df.Duration.skew()
df.Claim.skew()
#--------------------------------------------------------------------------
#Fourth Moment Business Decision-measures peakedness of data distribution 
# leptokurtic(+)
# palykurtic(-)
# Normal(0)
print("Fourth Moment Business Decision")
print("kurtosis")
df.ID.kurt()
df.Age.kurt()
df.Duration.kurt()
df.Claim.kurt()


#-------------------------------VISUALIZATION------------
df.info()
#----------------------#UNIVARIATE PLOTS----------------------------------
#----#Bar Plots------
      #arange hepls us to get sequential numbers  
      
plt.bar(height = df.ID, x = np.arange(1, 62289))
plt.bar(height = df.Age,x=range(62288))
plt.show()

#HISTOGRAMS: used to address barplots drawback
plt.hist(df.ID)
plt.show()
plt.hist(df.Age)
plt.show()
plt.hist(df['Commision'])
plt.show()
plt.hist(df.Duration)
plt.show()
plt.hist(df['Net Sales'])
plt.show()
plt.hist(df.Claim)
plt.show()

#visualization of histogram through bins
'''
    default size of bins=10 in histograms
'''
plt.figure(figsize=(8,5))
plt.hist(df.Age,      #visualizing histogram on Age column of the dataset
         bins=[2,3,4,5,6],    #no.of bins =4 since a bin formed by 2 points
         color='black',
         edgecolor='red')
plt.xlabel('Age')
plt.show()
plt.ylabel('ID')
plt.title('Histogram of Age with custom bins')
plt.show()

#BOX PLOT
'''BOX PLOTS: used to visualize outliers
  box plot also called whiskers plot'''
plt.boxplot(df.ID)
plt.show()
sns.boxplot(df.Age)
plt.show()
plt.boxplot(df.Agency)
plt.show()
sns.boxplot(df['Agency Type'])
plt.show()
plt.boxplot(df.Commision)
plt.show()
sns.boxplot(df.Destination)
plt.show()
plt.boxplot(df['DistributionChannel'])
plt.show()
sns.boxplot(df.Duration)
plt.show()
sns.boxplot(df.Gender)
plt.show()
plt.boxplot(df['Net Sales'])
plt.show()
plt.boxplot(df['Product Name'])
plt.show()
plt.boxplot(df.Claim)
plt.show()


#-------BIVARIANT

#displaying the dataset information
df.info()
#size of the figure
plt.figure(figsize = (10, 8))
#adding features to the plot
plt.scatter(x = df.ID,y = df.Destination, color = 'green')
#id indicates x axis
plt.xlabel('ID')
#destination indicates y-axis
plt.ylabel('Destination')
#relation between x-axis and y-axis
plt.title('Correlation between ID and Product Name')
#displaying plot
plt.show()
#index location
df.iloc[:, 0:4].corr()




#--------------------------DATAPREPROCESSING------------------------
#Displaying dataset dimensions
df.shape
# finding the duplicates rows in DF
duplicate =df.duplicated(keep= 'last')
#displaying Boolean series
print("Boolean series indicating duplicates rows:")
print(duplicate)

#counting the total number of duplicate rows
total_duplicates=sum(duplicate)
print(f"\n total number of duplicates rows:{total_duplicates}")

#finding duplicate rows in DF .keeping the last occurance
duplicate_last = df.duplicated(keep= 'last')
duplicate_last

# Finding duplicate rows in DataFrame, marking all duplicates (keep=False)
duplicate_all = df.duplicated(keep= False)
duplicate_all

# Dropping duplicates, keeping the first occurrence of each duplicate
data_first=df.drop_duplicates()
print(f"shape of data after removing duplicates (keeping first occurance):{data_first.shape}")

# Dropping duplicates, keeping the last occurrence of each duplicate
data_last=df.drop_duplicates(keep='last')
print(f"shape of data after removing duplicates (keeping first occurance):{data_last.shape}")

# Dropping all duplicates, keeping no duplicates at all (removing all instances of duplicated rows)
data_no_duplicates=df.drop_duplicates(keep=False)
print(f"shape of data after removing duplicates (keep=False):{data_no_duplicates.shape}")


#-----------DUMMY
#we are replacing the dataframe size of the df object
df.drop(['ID','Agency'],axis = 1,inplace=True)

#----------------onehot encoding
#from sklearn module we are importing OneHotEncoder
from sklearn.preprocessing import OneHotEncoder
enc=OneHotEncoder(sparse_output=False)
#we are trasfroming the data with the index location 0-3 and we are storing in the object named as enc_df
enc_df = pd.DataFrame(enc.fit_transform(df.iloc[:,0:3]),
                      columns=enc.get_feature_names_out(
                          input_features=df.iloc[:,0:3].columns))
#information about the dataset

#--------------------missing values--------------
df.info()
print("\nCount of missing values in each column:")
#checking whether the missing values are present or not if present count of missing values
print(df.isna().sum())
#importing SimpleImputer from the sklearn.impute module
from sklearn.impute import SimpleImputer
#in this there is no missing values in numeric data so we dont perform any mean or median
#we have missing values in the Gender column it is a non numeric data we dont perform mean or median on it due to non numeric data so we perform mode operation here
mode_imputer=SimpleImputer(missing_values=np.nan,strategy='most_frequent')
df["Gender"] = mode_imputer.fit_transform(df[["Gender"]]).ravel()
#in this,here we get the sum of missing values in a gender column if we get the count is 0 then we conclude that there are no missing values in the gender column
df["Gender"].isna().sum()

#---------------------------feature scaling
#describing the dataset and stored in a object called des
des=df.describe()
#after the 5th index we are adding the index location
data1=df.iloc[:,5:]
#from sklearn library importing MinMaxScaler
from sklearn.preprocessing import MinMaxScaler
minmaxscale=MinMaxScaler()
#we have floating values in the dataset so we have to encode and store it in the data_encoded
data_encoded = pd.get_dummies(data1)
scaler = MinMaxScaler()
#transforming the data from data_encoded to df_norm
df_norm = scaler.fit_transform(data_encoded)
dataset_norm=pd.DataFrame(df_norm)
#describing the dataset and stored in a object named as res
res=dataset_norm.describe()

#--------------------------------outliers
df.plot(kind='box',
        figsize=(12,8), # Specifies the size of the plot
        subplots=True,   # Creates individual subplots for each column
        sharey=False,   # Allows different y-axis scales for each subplot
        color={"boxes":"blue","whiskers":"orange","medians":"black"},   # Allows different y-axis scales for each subplot
        patch_artist=True,   # Fills the boxes with color
        showfliers=True)    # Shows the outliers

# Adjusting the layout to prevent subplots from being too close
plt.subplots_adjust(wspace=0.8)
# Adding a title
plt.title('box plot for aa numeric columns')
# Display the plot
plt.show()
# Importing the necessary module
from feature_engine.outliers import Winsorizer
# Initializing the Winsorizer for 'Age' using IQR method
winsor_iqr= Winsorizer(capping_method = 'iqr',
                      tail ='both',
                      fold = 1.5, # Adjust the fold to control how much data gets capped
                      variables=['Age'])
# Fitting and transforming the 'Age' column and creating a new column 'Age_iqr'
df['Age_iqr']=winsor_iqr.fit_transform(df[['Age']])

insu_iqr= Winsorizer(capping_method = 'iqr',
                      tail ='both',
                      fold = 1.0,
                      variables=['Duration'])
df['Duration_iqr']=insu_iqr.fit_transform(df[['Duration']])

# Plotting box plot for Age_iqr
sns.boxplot(df['Age_iqr'])
plt.show()
# Plotting box plot for Duration_iqr
sns.boxplot(df['Duration_iqr'])
plt.show()
