
import numpy as np

np.random.seed(742)  # Set the random seed for reproducibility
def split_data(seed, n=10, train_frac=0.8):
    #np.random.seed(seed)  # Set the random seed for reproducibility
    data = np.arange(n)  # Generate 50 numbers: 0, 1, ..., 49
    np.random.shuffle(data)  # Shuffle the data

    # # Calculate the split index
    # split_index = int(n * train_frac)
    #
    # # Split the data
    # train_data = data[:split_index]
    # test_data = data[split_index:]
    #
    # return train_data, test_data

    # Number of training samples
    num_train_samples = int(n * train_frac)

    # Randomly choose train samples
    train_indices = np.random.choice(data, size=num_train_samples, replace=False)

    # Get test samples as the rest of the data
    test_indices = np.setdiff1d(data, train_indices)

    return train_indices, test_indices


# Parameters
n_runs = 2
#seeds = [742, 742]  # Two different seeds for two runs

# Run the simulation twice
# for seed in seeds:
#     print(f"Run with seed {seed}:")
for i in range(n_runs):
    train_data, test_data = split_data(7)  # Increment seed for each run
    print(f"  Round { i +1}:")
    print(f"    Train Data: {train_data}")
    print(f"    Test Data: {test_data}")
print()


