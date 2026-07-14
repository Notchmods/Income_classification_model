# Getting packages of libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter
import math
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

#Store information gathered from data frames here 
#(For Q1 Model only)
train_df=pd.read_csv("adult_supervised_train.csv")
test_df=pd.read_csv('adult_test.csv')


"""Training supervised model"""
def supervised_model_training(train_df):  
    #Store the model
    naive_bayes={
        "Priors":{},
        "Categorical_prob":{},
        "Continuous_data":{},
        "Categorical_data":{}
    }
    #Remove instances with missing values in any column (For in case)
    training_data_frames=train_df.replace("?",np.nan).dropna()

    #Store features in lists separating into categorical and continuous features
    categorical_attributes=['workclass','education','marital-status','occupation','relationship','race','sex','native-country']
    continuous_attributes=['age','education-num','capital-gain','capital-loss','hours-per-week']

    #Get key variables
    total_rows=len(training_data_frames)
    target_column="income"
    
    #Get unique labels from targeted class
    classes=training_data_frames[target_column].unique()

    #Store the income classification of the training data in here 
    actual=[]
    #Get actual score
    actual=training_data_frames['income'].values.tolist()

    
    """Split it into attributes and Concepts
    Concepts= Income levels <=50k or >50k
    """
    categorical_features(naive_bayes,training_data_frames,categorical_attributes) #Gather data from categorical attributes

    #Initialize naive_bayes model dictionary
    for class_value in classes:
        #Segregate instances into <=50k or >50k
        class_subset = training_data_frames[training_data_frames[target_column]==class_value] 
        class_count = len(class_subset) #Number of instances for each class/columns
        naive_bayes['Priors'][class_value]=class_count/total_rows #Gather priors statistics/ initial probability
    
        #Init both probability data
        naive_bayes['Categorical_prob'][class_value]={}
        naive_bayes['Continuous_data'][class_value]={}

        #Get categorical probability and store it in model
        categorical_probability(naive_bayes,categorical_attributes,class_subset,class_count,class_value)

        #Get continuous data and store it in the model for later prediction
        continuous_probability(naive_bayes,continuous_attributes,class_subset,class_count,class_value)

    #print(naive_bayes['Continuous_data'])

    #Store the find the attributes that are
    results = find_top_predictors(naive_bayes)

    #Print each columns- their class and their R values
    for attr, values in results.items():
        print(f"\n{attr}:")
        print("Top for >50K:", values[0])
        print("Top for <=50K:", values[-1])

    #Return the dictionary that stores the data in there
    return naive_bayes


#Predict an individual instances of test set
def predict_instances(row,model):
    #Store score in here
    class_scores={}

    #Compute the log posteriors for each class
    for class_value in model['Priors']:
        score=math.log(model['Priors'][class_value])

        #Add log probabilities to categorical features
        for attribute in model['Categorical_prob'][class_value]:
            x=row[attribute]
            prob=model['Categorical_prob'][class_value][attribute].get(x,1e-9)
            score+= math.log(prob)
    
        #Add log probabilities to Continuous features
        for attribute,data in model['Continuous_data'][class_value].items():
            x=row[attribute]
            mean=data['mean']
            variance=data['variance']
            score+=gaussian_likelihood(x,mean,variance)
        class_scores[class_value]=score
    predicted_class=max(class_scores,key=class_scores.get)

    #Return the predicted column and the score for each class
    return predicted_class,class_scores

#Predict all of the rows in the testing data
def predict_all(data_frames,model):
    predictions=[]
    #Apply predict_instances function to each row
    for i,rows in data_frames.iterrows():
        predict_class,j=predict_instances(rows,model)
        predictions.append(predict_class)
    #Return the list of predicted class and score 
    return predictions

#Gather unique labels from each categorical attributes into Categorical_data dictionary values
def categorical_features(naive_bayes,data_frames,attributes):
    #Check each columns and gather its class
    for attribute in attributes:
        #Count only the unique attributes in the columns
        naive_bayes['Categorical_data'][attribute]=data_frames[attribute].unique().tolist()
    return

#Get categorical probability for one class
def categorical_probability(model, attributes,class_subset,class_count,curr_class_value):
    #For each class within each features
    for attribute in attributes:
        #Gather frequency of each instances
        counts=class_subset[attribute].value_counts()
        
        #Get the total number for each attributes as well as category
        total_attribute_count=counts.sum()
        all_categories=model['Categorical_data'][attribute]
        num_categories=len(all_categories)
        
        temp_dict={}
        alpha=1 #let alpha=1 for La Place smoothing

        #Sum them up and calculate their probabilities
        for categories in all_categories:
            count=counts.get(categories,0)
            #Applied La Place smoothing for each cateogory and calculate their probability
            temp_dict[categories]=(count+alpha)/(total_attribute_count+alpha*num_categories)
        model['Categorical_prob'][curr_class_value][attribute]=temp_dict
    

#Using Gaussian function to gather the statistical details of of continuous function
def continuous_probability(model,attributes,class_subset,class_count,curr_class_value):
    #For each attributes gather the mean and variance and store them within continuous_data
    for attribute in attributes:
        mean=class_subset[attribute].mean()
        variance=class_subset[attribute].var(ddof=0)
        

        #Store mean variance within the naive_bayes dictionary for continuous_data section
        model['Continuous_data'][curr_class_value][attribute]={
            'mean':mean,
            'variance':variance
        }

#Formula to calculate Gaussian likelihood for continuous function
def gaussian_likelihood(data,mean,sigma):
    #If the variance is none, then there's 0 likelihood of it occurring
    if sigma==0:
        return 0
    #Calculate it with the Probability Density Function
    exponent=-((data-mean)**2)/(2*sigma)
    likelihood=-0.5*math.log(2*math.pi*sigma)+exponent
    return likelihood


#Find the probability ratio(R ratio) for each class of features (for q1 section3)
def find_top_predictors(model):
    #Store results here
    results = {}

    #Check only categorical data
    for attribute in model['Categorical_data']:
        results[attribute] = []

        #Collect highest probability in categorical data for each attribute
        for category in model['Categorical_data'][attribute]:
            high_R = model['Categorical_prob']['>50K'][attribute].get(category, 1e-9)
            low_R = model['Categorical_prob']['<=50K'][attribute].get(category, 1e-9)

            #Calculate the R ratio
            ratio = high_R / low_R

            results[attribute].append((category, ratio))

    #Return dictionray of resutls
    return results



"""

Evaluating Supervised Models

"""


from sklearn.metrics import classification_report, confusion_matrix

#Evaluate the model's performance
def evaluate_model(true_score,predicted_score):
    #Evaluate the model via classification report
    class_report=classification_report(true_score,predicted_score)
    
    #Confusion Matrix display
    cm= confusion_matrix(true_score,predicted_score)
    disp=ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')

    #Write the title for the matplotlib confusion matrix
    plt.title("Supervised Naive Bayes model confusion matrix")
    plt.show()

    #Return classification report
    return class_report

#Count all of the unseen instances
def count_unseen_instances(test_df, model, categorical_attributes):
    unseen_count = 0

    for i, row in test_df.iterrows():

        #Check features/column of that row
        for attr in categorical_attributes:
            #If there's none, then it hasn't been seen before increment the counter
            if row[attr] not in model['Categorical_data'][attr]:
                unseen_count += 1
                break
    return unseen_count
    
#Class 1 >50k, Class 2 <=50k
def compute_posterior_ratio(score, class_1, class_2):
    #Compute posterior log by subtracting the score of >50k and <=50k
    log_r = score[class_1] - score[class_2]

    #Prevent overflow
    if log_r > 700:
        return float('inf') #Highly confident that it's >50k
    if log_r < -700:
        return 0.0 #Highly confident that it's <=50k
    return math.exp(log_r)

#Predict results with the R ratio
def predict_all_with_ratio(data_frames, model):
    results = []

    #For each instances
    for i, row in data_frames.iterrows():
        #Predict the instances with Q1 predict_instances function
        predicted_class, class_scores = predict_instances(row, model)

        #Compute the posterior ratio for that instances
        r_value = compute_posterior_ratio(class_scores, '>50K', '<=50K')

        #Append the dictionary of prediction, R values and log score to the results list.
        results.append({
            "index": i,
            "predicted_class": predicted_class,
            "R": r_value,
            "log_score_<=50K": class_scores['<=50K'],
            "log_score_>50K": class_scores['>50K']
        })

    return pd.DataFrame(results)

#Calculate the confidence/posterior ratio
def confidence_ratios():
    # High confidence >50K predictions (high R)
    high_conf_50k_plus = ratio_df_merged[
        ratio_df_merged['predicted_class'] == '>50K'
    ].sort_values('R', ascending=False).head(3)
    
    # High confidence <=50K predictions (low R, near 0)
    high_conf_50k_minus = ratio_df_merged[
        ratio_df_merged['predicted_class'] == '<=50K'
    ].sort_values('R', ascending=True).head(3)
    
    # Near decision boundary (R close to 1)
    ratio_df_merged['boundary_dist'] = abs(ratio_df_merged['R']-1)
    near_boundary = ratio_df_merged.sort_values('boundary_dist').head(3)
    
    # Display with key features only
    key_columns = ['predicted_class', 'R', 'age', 'education', 
                'occupation', 'marital-status', 'hours-per-week']

    #Display top 3 instances of confidence ratio <=50k, >50k, R=1
    print("High confidence >50K: \n",high_conf_50k_plus[key_columns].to_string())
    print("High confidence <=50K \n",high_conf_50k_minus[key_columns].to_string())
    print("\n c. Near decision boundary (R = 1)\n",near_boundary[key_columns].to_string())
    

#Train Q1 model in here (to store variables)
nb=supervised_model_training(train_df)


#Import test data
test_df=pd.read_csv('adult_test.csv')

#Run actual test
actual_test=test_df['income'].values.tolist()

#Calculate probability ratio and store it in dataframe
ratio_df=predict_all_with_ratio(test_df,nb)

print("Unseen instances:",count_unseen_instances(test_df,nb,categorical_attributes=['workclass','education','marital-status','occupation','relationship','race','sex','native-country']))
print(evaluate_model(actual_test, predict_all(test_df, nb)))


# Merge R values with original test data to see feature values
test_df_clean = test_df.reset_index(drop=True)
ratio_df_merged = ratio_df.copy()
ratio_df_merged = ratio_df_merged.join(test_df_clean)

#Display confidence ratio
confidence_ratios()





