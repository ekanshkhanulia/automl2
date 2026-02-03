import argparse
import ConfigSpace
import logging
import matplotlib.pyplot as plt
import pandas as pd

from surrogate_model import SurrogateModel
from ipl import IPLExtrapolation     # <-- your IPL class


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_space_file', type=str, default='lcdb_config_space_knn.json')
    parser.add_argument('--configurations_performance_file', type=str, default='config_performances_dataset-1457.csv')
    parser.add_argument('--minimal_anchor', type=int, default=256)
    parser.add_argument('--max_anchor_size', type=int, default=16000)
    parser.add_argument('--num_iterations', type=int, default=10)
    return parser.parse_args()


def run(args):
    
    config_space = ConfigSpace.ConfigurationSpace.from_json(args.config_space_file)

    # Load surrogate training data
    df = pd.read_csv(args.configurations_performance_file)

    # Build surrogate
    surrogate_model = SurrogateModel(config_space)
    surrogate_model.fit(df)

    # Build IPL evaluator
    ipl = IPLExtrapolation(
        surrogate_model,
        args.minimal_anchor,
        args.max_anchor_size
    )

    best_so_far = None

    for idx in range(args.num_iterations):

        
        theta_new = dict(config_space.sample_configuration())

        
        result = ipl.evaluate_model(best_so_far, theta_new)

        
        final_result = result[-1][1]

        
        if best_so_far is None or final_result < best_so_far:
            best_so_far = final_result

        # Plot curve
        x_vals = [t[0] for t in result]
        y_vals = [t[1] for t in result]
        plt.plot(x_vals, y_vals, "-o")

    plt.xlabel("Anchor size")    
    plt.ylabel("Predicted performance error")

    plt.show()


if __name__ == '__main__':
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    run(parse_args())