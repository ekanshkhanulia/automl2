import logging
import numpy as np
import typing

from vertical_model_evaluator import VerticalModelEvaluator

class LCCV(VerticalModelEvaluator):
    
    @staticmethod
    def optimistic_extrapolation(
        previous_anchor: int, previous_performance: float, 
        current_anchor: int, current_performance: float, target_anchor: int
    ) -> float:
        """
        Calculates optimistic extrapolation .
        """

        if previous_anchor == current_anchor:
            return current_performance
        
        slope = (previous_performance - current_performance) / (previous_anchor - current_anchor)

        optimistic_value = current_performance + (target_anchor - current_anchor) * slope

        return float(optimistic_value)
    
    def evaluate_model(self, best_so_far: typing.Optional[float], configuration: typing.Dict) -> typing.List[typing.Tuple[int, float]]:
        

        evaluations: typing.List[typing.Tuple[int, float]] = []

        # No best so far -: evaluate only at final anchor
        if best_so_far is None:
            theta_final = configuration.copy()
            theta_final["anchor_size"] = self.final_anchor        
            perf_final = self.surrogate_model.predict(theta_final)

            evaluations.append((self.final_anchor, perf_final))
            return evaluations
        
        # Build 
        anchors = []
        a = int(self.minimal_anchor)
        while a < self.final_anchor:
            anchors.append(a)
            a *= 2
        anchors.append(int(self.final_anchor))

        prev_anchor = None
        prev_perf = None

        for anchor in anchors:
            theta_now = configuration.copy()
            theta_now["anchor_size"] = anchor                     

            current_perf = self.surrogate_model.predict(theta_now)
            evaluations.append((anchor, current_perf))

            
            if prev_anchor is not None:
                optimistic_full = self.optimistic_extrapolation(
                    previous_anchor=prev_anchor,
                    previous_performance=prev_perf,
                    current_anchor=anchor,
                    current_performance=current_perf,
                    target_anchor=self.final_anchor
                )

                # early-stop rule
                if optimistic_full >= best_so_far:                
                    break

            prev_anchor = anchor
            prev_perf = current_perf

        return evaluations
