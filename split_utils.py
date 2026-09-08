from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def train_test_splits(temp_data_df:pd.DataFrame, split:str, validation_ratio:float, test_ratio:float, feature_names:list[str], response_label:str, class_dict: dict,
                      use_test=False, randomstate:int = 0, subset:list[int] = [], stratified_quantiles:int = 10, verbose:bool = True,
                      defined_training_set:list=[], defined_validation_set:list=[], defined_test_set:list=[],
                      validation_class: str|None = None, test_class: str|None = None) -> tuple[list[str], list[str], list[str]]:

    """
    Given the main dataframe and some parameters, return lists of y index values for training, validation, and potentially test sets.
    Training ratio is 1 - validation_ratio - test_ratio.

    :data_df: The master dataframe with x# column names and the first two columns as 'response' and 'y_class'
    :split: 'random', 'ks', 'y_equidistant', 'stratified', 'class', 'define', 'none'; Type of split to use
    :validation_ratio: Ratio of the data to use as a validation set
    :test_ratio: Ratio of the data to use as a test set
    :feature_names: List of parameter labels corresponding to the parameter column names in the dataframe
    :response_label: The name of the response column in the dataframe
    :class_dict: Dictionary mapping class labels to their corresponding indices
    :validation_class: Class label to use for the validation set (if any)
    :test_class: Class label to use for the test set (if any)
    :use_test: Whether to return a test set in addition to the training and validation sets
    :randomstate: Seed to use when chosing the random split
    :defined_training_set: Y indexes corresponding to a manual training set. Only used if split == 'define'
    :defined_validation_set: Y indexes corresponding to a manual validation set. Only used if split == 'define'
    :defined_test_set: Y indexes corresponding to a manual test set. Only used if split == 'define'
    :subset: The subset of y indexes to use for another split method, originally used for MLR after a classification algorithm
    :verbose: Whether to print the extended report
    """

    # Trim the data_df to only the subset if given
    if (subset == []):
        data_df = temp_data_df.copy()
    else:
        data_df = temp_data_df.loc[subset, :].copy()

    x = data_df[feature_names].to_numpy() # Array of just feature values (X_sel)
    y = data_df[response_label].to_numpy() # Array of response values (y_sel)

    # Calculate the sizes of the training, validation, and test sets
    validation_size = int(len(data_df.index)*validation_ratio) # Number of points in the validation set
    test_size = 0
    if use_test:
        test_size = int(len(data_df.index)*test_ratio) # Number of points in the test set

    train_size = len(data_df.index) - validation_size - test_size
    test_set = []

    if split == "random":
        # Purely random split
        random.seed(a = randomstate)
        validation_set = random.sample(list(data_df.index), k = validation_size)
        if use_test:
            test_set = random.sample([x for x in data_df.index if x not in validation_set], k = test_size)
        training_set = [x for x in data_df.index if x not in test_set and x not in validation_set]

    elif split == "stratified":
        # Stratified split based on the response variable, gives sets distributed over {stratified_quantiles} bins
        y_binned = pd.qcut(y, q=stratified_quantiles, labels=False, duplicates='drop')
        training_set, validation_set = train_test_split(range(len(data_df.index)), test_size=validation_size + test_size, stratify=y_binned, random_state=randomstate)

        if use_test:
            validation_set, test_set = train_test_split(validation_set, test_size=test_size, stratify=y_binned[validation_set], random_state=randomstate)

        training_set = list(data_df.index[training_set])
        validation_set = list(data_df.index[validation_set])
        if use_test:
            test_set = list(data_df.index[test_set])

    elif split == "ks":
        # Kennard-Stone algorithm split
        validation_set_index, training_set_index = kennardstonealgorithm(x, validation_size + test_size, randomstate)

        if use_test:
            validation_set_temp_index, test_set_temp_index = kennardstonealgorithm(x[validation_set_index], validation_size, randomstate)

            test_set_index = [validation_set_index[i] for i in test_set_temp_index]
            validation_set_index = [validation_set_index[i] for i in validation_set_temp_index]

            test_set = list(data_df.index[test_set_index])

        training_set = list(data_df.index[training_set_index])
        validation_set = list(data_df.index[validation_set_index])

    elif split == "y_equidistant":
        # Splitting that maximizes the spread of y values in the test set
        no_extrapolation = True # If True, the min and max y values are removed from the dataset before splitting

        if no_extrapolation:
            # Identify the min and max y values and remove them from the dataset for the KS algorithm
            y_min = np.min(y)
            y_max = np.max(y)
            y_internal = np.array(([i for i in y if i not in [y_min,y_max]])) # y values without the min and max
            y_internal_indices = [i for i, val in enumerate(y) if val != y_min and val != y_max] # indices of y that are in y_internal
            y_extrema_indices = [i for i, val in enumerate(y) if val == y_min or val == y_max] # indices of y that are not in y_internal

            # Run the KS algorithm on the internal y values
            y_internal_formatted = y_internal.reshape(np.shape(y_internal)[0], 1)
            # training_set_index, validation_set_index = kennardstonealgorithm(y_internal_formatted, train_size, randomstate)
            validation_set_index, training_set_index = kennardstonealgorithm(y_internal_formatted, test_size+validation_size, randomstate)

            if use_test:
                validation_set_temp_index, test_set_temp_index = kennardstonealgorithm(y_internal_formatted[validation_set_index], validation_size, randomstate)

            # Convert indices relative to y_internal
            if use_test:
                test_set_index = [validation_set_index[i] for i in test_set_temp_index]
                validation_set_index = [validation_set_index[i] for i in validation_set_temp_index]

            # Convert indices relative to y
            training_set_index = sorted([y_internal_indices[i] for i in list(training_set_index)] + y_extrema_indices)
            validation_set_index = sorted([y_internal_indices[i] for i in validation_set_index])
            if use_test:
                test_set_index = sorted([y_internal_indices[i] for i in test_set_index])

        else:
            y_formatted = y.reshape(np.shape(y)[0], 1)
            training_set_index, validation_set_index = kennardstonealgorithm(y_formatted, train_size, randomstate)
            if use_test:
                validation_set_temp_index, test_set_temp_index = kennardstonealgorithm(y_formatted[validation_set_index], validation_size, randomstate)
                test_set_index = [validation_set_index[i] for i in test_set_temp_index]
                validation_set_index = [validation_set_index[i] for i in validation_set_temp_index]

        # Convert indices to row names
        training_set = list(data_df.index[training_set_index])
        validation_set = list(data_df.index[validation_set_index])
        if use_test:
            test_set = list(data_df.index[test_set_index])

    elif split == 'define':
        # Manually defined training and test sets
        training_set = defined_training_set
        test_set = defined_test_set
        validation_set = defined_validation_set

        if training_set == []:
            training_set = [x for x in data_df.index if x not in test_set and x not in validation_set]
        if validation_set == []:
            validation_set = [x for x in data_df.index if x not in training_set and x not in test_set]

    elif split == "class":
        try:
            validation_set = class_dict[validation_class]
        except KeyError:
            print('No valid class found for validation set.')
            exit()

        if use_test:
            try:
                test_set = class_dict[test_class]
            except KeyError:
                print('No valid class found for test set.')
                exit()

        training_set = [x for x in data_df.index if x not in test_set and x not in validation_set]

    elif split == "none":
        # No split, just use the entire dataset as the training set
        training_set = data_df.index.to_list()
        test_set = []
        validation_set = []

    else:
        raise ValueError("split option not recognized")

    if(verbose):
        y_train = data_df.loc[training_set, response_label]
        y_validate = data_df.loc[validation_set, response_label]
        y_test = data_df.loc[test_set, response_label]

        print(f"Training Set: {training_set}")
        print(f'Validation Set: {validation_set}')
        if use_test: print(f"Test Set: {test_set}")
        if set(training_set).union(set(test_set)).union(set(validation_set)) != set(data_df.index):
            print('Missing indices!')

        print("\nTraining Set size: {}".format(len(training_set)))
        print('Validation Set size: {}'.format(len(validation_set)))
        if use_test: print("Test Set size: {}".format(len(test_set)))
        print("\nTraining Set mean: {:.3f}".format(np.mean(y_train)))
        print("Validation Set mean: {:.3f}".format(np.mean(y_validate)))
        if use_test: print("Test Set mean: {:.3f}".format(np.mean(y_test)))

        # Plot the distribution of the sets
        plt.figure(figsize=(5, 5))
        hist, bins = np.histogram(y,bins="auto")

        hist_data = [y_train, y_validate, y_test] if use_test else [y_train, y_validate]
        hist_labels = ['y_train', 'y_validate', 'y_test'] if use_test else ['y_train', 'y_validate']
        hist_colors = ['black', '#BE0000', '#008090'] if use_test else ['black', '#BE0000']
        plt.hist(hist_data, bins, alpha=0.5, stacked=True, label=hist_labels, color=hist_colors)

        # plt.hist(y_train, bins, stacked=True, alpha=0.5, label='y_train',color="black")
        # if use_test: plt.hist(y_validate, bins, stacked=True, alpha=0.5, label='y_validate',color="red")
        # plt.hist(y_test, bins, stacked=True, alpha=0.5, label='y_test')

        plt.legend(loc='best')
        plt.xlabel(response_label,fontsize=20)
        plt.ylabel("N samples",fontsize=20)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.tight_layout()
        plt.show()

    return training_set, validation_set, test_set

def kennardstonealgorithm(X:np.ndarray, k:int, randomseed:int = 0) -> tuple[list[int], list[int]]:
    X = np.array( X )
    originalX = X
    np.random.seed(randomseed)

    # Find the average value vector of the dataset and calculate the distance of each sample to the average value
    distancetoaverage = ( (X - np.tile(X.mean(axis=0), (X.shape[0], 1) ) )**2 ).sum(axis=1)

    # Find the sample with the maximum distance to the average value
    maxdistancesamplenumber = np.where( distancetoaverage == np.max(distancetoaverage) )
    # maxdistancesamplenumber = maxdistancesamplenumber[0][0] # This line selects the first occurance of the maximum distance with the second index
    maxdistancesamplenumber = np.random.choice(maxdistancesamplenumber[0]) # This line randomly selects one of the maximum distance samples
    selectedsamplenumbers = list()
    selectedsamplenumbers.append(maxdistancesamplenumber)

    # Remove the sample with the maximum distance to the average value from the dataset
    remainingsamplenumbers = np.arange( 0, X.shape[0], 1)
    X = np.delete( X, selectedsamplenumbers, 0)
    remainingsamplenumbers = np.delete( remainingsamplenumbers, selectedsamplenumbers, 0)

    for iteration in range(1, k):
        selectedsamples = originalX[selectedsamplenumbers,:]
        mindistancetoselectedsamples = list()
        for mindistancecalculationnumber in range( 0, X.shape[0]):
            distancetoselectedsamples = ( (selectedsamples - np.tile(X[mindistancecalculationnumber,:], (selectedsamples.shape[0], 1)) )**2 ).sum(axis=1)
            mindistancetoselectedsamples.append( np.min(distancetoselectedsamples) )
        maxdistancesamplenumber = np.where( mindistancetoselectedsamples == np.max(mindistancetoselectedsamples) )
        # maxdistancesamplenumber = maxdistancesamplenumber[0][0] # This line selects the first occurance of the maximum distance with the second index
        maxdistancesamplenumber = np.random.choice(maxdistancesamplenumber[0]) # This line randomly selects one of the maximum distance samples
        selectedsamplenumbers.append(remainingsamplenumbers[maxdistancesamplenumber])
        X = np.delete( X, maxdistancesamplenumber, 0)
        remainingsamplenumbers = np.delete( remainingsamplenumbers, maxdistancesamplenumber, 0).tolist()

    return(selectedsamplenumbers, remainingsamplenumbers)

