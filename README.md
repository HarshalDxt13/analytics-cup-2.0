# Keep Him in Front: Measuring Defensive Set-Up Against Off-Ball Runs with Body Pose Data


> "If I have to make a tackle, I have already made a mistake."
> Paolo Maldini

## Introduction

Defenders are commonly evaluated on outcomes such as tackles, chances conceded and goals. Outcomes, however, combine the defender's actions with the opponent's quality and luck. In the era of reels and short clips, one bad outcome can label a defender a flop. As Maldini suggests, the defending happens earlier, in the set-up before the duel. Coaches usually describe this as keeping the runner in front of you. This set-up has not been measured at scale, because event data records only on-ball actions and tracking data captures a player's position but not his body orientation.
 
This study asks whether a defender's orientation at the start of an off-ball run affects its outcome, and whether this set-up can be measured for individual defenders, so that they can be judged on what they control as well as on the outcome.

## Methods

This study looks at 826 off-ball runs from the two A-League 2024/25 matches. At the start of each run, the marker (the closest opponent), the cover (the marker's nearest teammate between the runner and goal) and the direction each faces, taken from the shoulders and hips, are derived from the pose data.
 
Each run is classified into one of three states. In the first, the runner is in front of the marker, within 90° of the direction he faces. In the second, the runner is behind the marker but in front of the cover (rescued). In the third, the runner is behind both (unseen). Effects are estimated with linear regression for separation gained (metres) and logistic regression for dangerous runs (odds ratios), controlling for defender distance, speed, goal-side position, run type, pitch third, defensive phase and match. Standard errors are clustered by defender. More complex models were not used, because with only two matches the aim was results that read directly in metres and odds, each with a confidence interval. The full analysis is in `submission.ipynb`.

## Results

The effect of body orientation is not gradual. It starts at a clear line, the shoulder. While the runner is in front of the marker, the exact angle makes little difference, but once he gets behind that line, he gains around half a metre of extra space.
 
Defending a run is a job for two players. When the marker loses the runner but the cover has him in front (25% of runs), the run is no more likely to become dangerous. When neither has him in front (15% of runs), the runner gains around a metre of extra space and the run is about 2.6 times as likely to become dangerous. Changing the angle threshold, the way the marker and cover are chosen, or keeping only the most accurate pose data did not change the conclusion. Unseen runs came out more dangerous every time. A defender further away, who is not responsible for the runner, made no difference when facing him.

<p align="center">
  <img src="figs/fig_three_states.png" width="600" alt="When a run starts, who has the runner in front of him?">
</p>
<p align="center"><em>Figure 1. The three states at the start of a run.</em></p>

Outcomes alone are an incomplete measure of individual defending, since a well set-up defender can still concede a dangerous run. Each defender's set-up is therefore also rated against what an average defender would do in the same situations, in the same spirit as expected goals. Defenders with only a few runs are kept close to the average, so a handful of moments cannot make anyone look extreme. With two matches, these ratings demonstrate the approach rather than rank players (Fig. 2).

<p align="center">
  <img src="figs/scouting_card.png" width="600" alt="Example defender rating">
</p>
<p align="center"><em>Figure 2. Example defender rating from the two matches.</em></p>

## Conclusion

Defensive set-up at the start of an off-ball run is both measurable and consequential. The data support the coaching principle and refine it. The relevant line is the shoulder, and responsibility is shared between the marker and the cover. A good set-up does not guarantee a good outcome, but it lowers the risk, and unlike the outcome it is fully in the defender's control. This adds a second way of judging defenders, alongside the outcomes, by the habits they show.
 
The main limitation to this approach is the amount of data. Two matches are enough to show the effect across runs, but not yet enough to rate individual defenders reliably. With a full season of pose data, clubs could use the same measures in recruitment, and coaches could track how often each defender gets his set-up wrong, and whether that improves over a season. The ratings could also be weighted towards the situations a team's system creates, such as a high line, where the space a runner gains from a poor set-up appeared largest in this data.

## How to Run
 
Requires Python 3.10+ and git.
 
```bash
git clone https://github.com/HarshalDxt13/analytics-cup-2.0.git
cd analytics-cup-2.0
pip install -r requirements.txt jupyter
jupyter notebook submission.ipynb       
```
