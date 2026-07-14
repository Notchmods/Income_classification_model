import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.semi_supervised import LabelPropagation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


"""Several variations of semi-supervised naive bayes model
1. Training supervised_ models 
2. Training with all unlabelled instances
3. Only instances labelled as high confidence by Q1
4.Iterative Label Propagation """

#Train supervised naive bayes model
def supervised_nb(train_part_supervised, validation_supervised):
    supervised_model = supervised_model_training(train_part_supervised)
    val_acc, val_report = evaluate_on_validation(supervised_model, validation_supervised)

    return {
        "method": "supervised_nb",
        "model": supervised_model,
        "values_accuracy": val_acc,
        "val_report": val_report
    }

#Training with High confident data from supervised model
def high_confidence_nb(train_part_supervised, validation_supervised, unlabelled_df, attributes, high_threshold=10):
    #Train supervised model
    supervised_model = supervised_model_training(train_part_supervised)

    #Calculate the ratio for all predictions formed by supervised model
    ratio_df = predict_all_with_ratio(unlabelled_df[attributes], supervised_model)

    #Take only the high confidence predictions
    high_conf_mask = (ratio_df["R"] >= high_threshold) | (ratio_df["R"] <= 1 / high_threshold)
    selected_idx = ratio_df.loc[high_conf_mask, "index"]

    
    #Select unlabelled instances
    selected_unlabelled = unlabelled_df.loc[selected_idx].copy()
    selected_unlabelled["income"] = ratio_df.loc[high_conf_mask].set_index("index").loc[selected_idx, "predicted_class"].values

    #Combined labelled and unlabelled instances
    combined_df = pd.concat([train_part_supervised, selected_unlabelled], ignore_index=True)
    semi_model = supervised_model_training(combined_df)

    #Accuracy and validation report
    val_acc, val_report = evaluate_on_validation(semi_model, validation_supervised)

    return {
        "method": f"high_confidence_R_{high_threshold}",
        "model": semi_model,
        "combined_df": combined_df,
        "num_selected": len(selected_unlabelled),
        "values_accuracy": val_acc,
        "val_report": val_report
    }

#Training with unlabelled instances
def all_unlabelled(train_part_supervised, validation_supervised, unlabelled_df, attributes):
    supervised_model = supervised_model_training(train_part_supervised)

    pseudo_labels = predict_all(unlabelled_df[attributes], supervised_model)

    pseudo_df = unlabelled_df.copy()
    pseudo_df['income'] = pseudo_labels

    combined_df = pd.concat([train_part_supervised, pseudo_df], ignore_index=True)
    semi_model = supervised_model_training(combined_df)

    #Evaluate the models
    val_acc, val_report = evaluate_on_validation(semi_model, validation_supervised)

    return {
        "method": "all_pseudo_labels",
        "model": semi_model,
        "num_selected": len(pseudo_df),
        "combined_df": combined_df,
        "values_accuracy": val_acc,
        "val_report": val_report
    }

    
#Run iterative 
def iterative_nb(train_part_supervised, validation_supervised, unlabelled_df, attributes):
    supervised_model = supervised_model_training(train_part_supervised)

    #
    half = len(unlabelled_df) // 2
    first_half = unlabelled_df.iloc[:half].copy()
    second_half = unlabelled_df.iloc[half:].copy()

    #Pseudo-label first half
    first_labels = predict_all(first_half[attributes], supervised_model)
    first_half["income"] = first_labels

    combined_step1 = pd.concat([train_part_supervised, first_half], ignore_index=True)
    model_step1 = supervised_model_training(combined_step1)

    #Pseudo-label second half using updated model
    second_labels = predict_all(second_half[attributes], model_step1)
    second_half["income"] = second_labels

    final_combined = pd.concat([combined_step1, second_half], ignore_index=True)
    final_model = supervised_model_training(final_combined)

    val_acc, val_report = evaluate_on_validation(final_model, validation_supervised)

    return {
        "method": "iterative_50_50",
        "model": final_model,
        "num_selected": len(unlabelled_df),
        "combined_df": final_combined,
        "values_accuracy": val_acc,
        "val_report": val_report
    }

#Evaluate each section for validation set
def evaluate_on_validation(model, validation_df):
    #Grab every column except the income column
    X_val = validation_df.drop(columns=['income'])

    #Income column (target label) for validation set
    y_val = validation_df['income']

    #Predict laels for validation set
    y_pred_val = predict_all(X_val, model)

    #Get an accuracy score
    acc = accuracy_score(y_val, y_pred_val)
    return acc, classification_report(y_val, y_pred_val, output_dict=True)
    
#Compare every instance of labelled propagation
def compare_strats():
    supervised_df = pd.read_csv("adult_supervised_train.csv").replace("?", np.nan).dropna()
    unlabelled_df = pd.read_csv("adult_unlabelled.csv").replace("?", np.nan).dropna()

    categorical_attributes = [
        'workclass','education','marital-status','occupation',
        'relationship','race','sex','native-country'
    ]
    continuous_attributes = [
        'age','education-num','capital-gain','capital-loss','hours-per-week'
    ]

    #Combine both categorical and continuous features
    attributes = categorical_attributes + continuous_attributes

    #Cross validate sets
    train_part_supervised, validation_supervised = train_test_split(
        supervised_df,
        test_size=0.2,
        random_state=42,
        stratify=supervised_df['income']
    )

    
    results = []

    #Get results for each model by training them with validation datasets

    all_unlabelled_nb = all_unlabelled(
        train_part_supervised, validation_supervised, unlabelled_df, attributes
    )
    results.append(all_unlabelled_nb)

    high_conf = high_confidence_nb(
        train_part_supervised, validation_supervised, unlabelled_df, attributes, high_threshold=10
    )
    results.append(high_conf)

    iterative = iterative_nb(
        train_part_supervised, validation_supervised, unlabelled_df, attributes
    )
    results.append(iterative)

    #Sort the summary data based on highest to lowest accuracy
    summary = pd.DataFrame([
        {
            "method": r["method"],
            "values_accuracy": r["values_accuracy"],
            "num_selected": r.get("num_selected", None)
        }
        for r in results
    ]).sort_values("values_accuracy", ascending=False)
    
    return results, summary, validation_supervised

#Display label propagation variations results
def display_label_propagation_eval():

    #Print summary
    results, summary, validation_supervised = compare_strats()
    print(summary)

    #Get the bestresults
    best_result = max(results, key=lambda x: x["values_accuracy"])
    best_q3_model = best_result["model"]

    #Display best result accuracy
    print("Best method:", best_result["method"])
    print("Best validation accuracy:", best_result["values_accuracy"])
    return best_q3_model, best_result





"""


Evaluate Semi-supervised model

"""


#Import test data 
test_df=pd.read_csv('adult_test.csv').dropna()
actual_test=test_df['income'].values.tolist()

#Evaluate the model's performance
def evaluate_model(true_score,predicted_score,name): 
    #Evaluate the model via classification report
    class_report=classification_report(true_score,predicted_score)
    
    #Confusion Matrix display
    cm= confusion_matrix(true_score,predicted_score)
    disp=ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')

    #Display title for the Confusion Matrix
    plt.title(f"{name}")
    plt.show()
    
    return class_report

#Find the top features that predict the income class
def compare_top_predictors(supervised_model, best_q3_model):
    #Find the top R value for each models
    top_pred_supervised = find_top_predictors(supervised_model)
    top_pred_label_prop = find_top_predictors(best_q3_model)
    
    rows = []
    #For each feature get R value for both supervised and semi-supervised model and append them to rows
    for attribute in top_pred_supervised:
        supervised_top = top_pred_supervised[attribute][0]
        label_prop_top = top_pred_label_prop[attribute][0]
        rows.append({
            'feature': attribute,
            'supervised_top_category': supervised_top[0],
            'supervised_R': round(supervised_top[1], 2),
            'label_prop_top_category': label_prop_top[0],
            'label_prop_R': round(label_prop_top[1], 2),
            'changed': 'YES' if supervised_top[0] != label_prop_top[0] else 'NO'
        })

    #Print out top changes
    print("Top predictor changes Q1 vs Q3: ")
    print(pd.DataFrame(rows).to_string())

#Compare features parameter
def compare_feature_parameters(supervised_model, best_q3_model):
    continuous_attributes = ['age','education-num','capital-gain','capital-loss','hours-per-week']
    categorical_attributes = ['workclass','education','marital-status','occupation','relationship','race','sex','native-country']

    # Continuous comparison
    rows = []
    for attr in continuous_attributes:
        for cls in ['>50K', '<=50K']:
            sup = supervised_model['Continuous_data'][cls][attr]
            semi = best_q3_model['Continuous_data'][cls][attr]
            rows.append({
                'feature': attr, 'class': cls,
                'mean_q1': round(sup['mean'], 3),
                'mean_q3': round(semi['mean'], 3),
                'var_q1': round(sup['variance'], 3),
                'var_q3': round(semi['variance'], 3)
            })

    
    print(" Continuous feature changes")
    print(pd.DataFrame(rows).to_string())

    # Categorical comparison
    print("\n Categorical probability changes (diff > 0.01) ")
    for attr in categorical_attributes:
        rows = []
        for cat in supervised_model['Categorical_data'][attr]:
            for cls in ['>50K', '<=50K']:
                sup_p = supervised_model['Categorical_prob'][cls][attr].get(cat, 0)
                semi_p = best_q3_model['Categorical_prob'][cls][attr].get(cat, 0)
                if abs(semi_p - sup_p) > 0.01:
                    rows.append({
                        'category': cat, 'class': cls,
                        'prob_q1': round(sup_p, 4),
                        'prob_q3': round(semi_p, 4),
                        'diff': round(semi_p - sup_p, 4)
                    })
        if rows:
            print(f"\n{attr}:")
            print(pd.DataFrame(rows).to_string())
            

# Get best Q3 model based on validation performance
best_q3_model, best_result = display_label_propagation_eval()
print("Q3 model used:", best_result["method"])

# Q1 model for comparison
supervised_model = supervised_model_training(train_df)

# Evaluate both on test set
supervised_prediction = predict_all(test_df, supervised_model)
semi_supervised_prediction = predict_all(test_df, best_q3_model)

print(evaluate_model(actual_test, supervised_prediction, "Q1 Supervised Naive Bayes Model"))

#Classification report for Semi-supervised models
print(evaluate_model(actual_test, semi_supervised_prediction, "Q3 Semi-Supervised Naive Bayes with label propagation"))

#Compare feature parameter for both categorical and continuous data
compare_feature_parameters(supervised_model, best_q3_model)

#Compare top predictors for each features of both models
compare_top_predictors(supervised_model, best_q3_model)
