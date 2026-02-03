

import logging
import numpy as np
import typing
from scipy.optimize import curve_fit

from vertical_model_evaluator import VerticalModelEvaluator


class IPLExtrapolation(VerticalModelEvaluator):
    """
    Simplified IPL (Inverse Power Law) learning-curve extrapolation evaluator.

    Steps:
    1) Evaluate config on a fixed small-anchor schedule using surrogate.
    2) Fit inverse power law f(s) = a - b * s^{-c}.
    3) Predict performance at full anchor.
    4) If prediction can't beat best_so_far -> discard (return partial curve).
       Else -> evaluate on full anchor and return curve + final point.
    """

    def __init__(
        self,
        surrogate_model,
        minimal_anchor: int,
        final_anchor: int,
        ipl_schedule: typing.Optional[typing.List[int]] = None
    ) -> None:
        super().__init__(surrogate_model, minimal_anchor, final_anchor)

        if ipl_schedule is None:
            ipl_schedule = [ 256,512,1024,2048,4096,8192]

        filtered = [a for a in ipl_schedule if a >= self.minimal_anchor and a < self.final_anchor]
        if len(filtered) == 0:
            filtered = [self.minimal_anchor]

        self.ipl_schedule = filtered

    @staticmethod
    def _ipl_function(s: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """Inverse Power Law: f(s) = a - b * s^{-c}"""
        return a - b * np.power(s, -c)

    def evaluate_model(
        self,
        best_so_far: typing.Optional[float],
        configuration: typing.Dict
    ) -> typing.List[typing.Tuple[int, float]]:
        
        evaluations: typing.List[typing.Tuple[int, float]] = []

        # If no best yet, evaluate only on final anchor
        if best_so_far is None:
            theta_final = configuration.copy()
            theta_final["anchor_size"] = self.final_anchor     
            perf_final = self.surrogate_model.predict(theta_final)
            evaluations.append((self.final_anchor, perf_final))
            return evaluations

        
        for anchor in self.ipl_schedule:
            theta_now = configuration.copy()
            theta_now["anchor_size"] = anchor                 
            perf = self.surrogate_model.predict(theta_now)
            evaluations.append((anchor, perf))

        
        if len(evaluations) < 3:
            theta_final = configuration.copy()
            theta_final["anchor_size"] = self.final_anchor    
            perf_final = self.surrogate_model.predict(theta_final)
            evaluations.append((self.final_anchor, perf_final))
            return evaluations

        s_vals = np.array([p[0] for p in evaluations], dtype=float)
        c_vals = np.array([p[1] for p in evaluations], dtype=float)

        
        p0 = [
            float(c_vals[-1]),
            float(max(1e-8, c_vals[0] - c_vals[-1])),
            0.5
        ]

        try:
            params, _ = curve_fit(
                self._ipl_function,
                s_vals,
                c_vals,
                p0=p0,
                maxfev=10000
            )
            a_hat, b_hat, c_hat = params
            pred_full = float(self._ipl_function(
                np.array([self.final_anchor], dtype=float),
                a_hat, b_hat, c_hat
            )[0])
        except Exception as e:
            logging.debug(f"IPL curve fit failed: {e}. Falling back.")
            pred_full = float(c_vals[-1])

        # Discard if predicted final is not better
        if pred_full >= best_so_far:
            return evaluations

        #  Evaluate full anchor
        theta_final = configuration.copy()
        theta_final["anchor_size"] = self.final_anchor         
        perf_final = self.surrogate_model.predict(theta_final)
        evaluations.append((self.final_anchor, perf_final))

        return evaluations