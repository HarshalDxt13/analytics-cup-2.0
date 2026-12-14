# Keep Him in Front: Measuring Defensive Set-Up Against Off-Ball Runs with Body Pose Data


> "If I have to make a tackle, I have already made a mistake."
> Paolo Maldini

## Introduction

Defenders are commonly evaluated on outcomes: tackles, chances conceded and goals. Outcomes, however, combine the defender's actions with the quality of the opponent and chance, and in the era of clips one such bad outcome can label a defender a flop. As Maldini suggests, the defending happens earlier, in the set-up before the duel. Coaching practice expresses this as keeping the runner in front. This set-up has not been measured at scale: event data records only on-ball actions, and tracking data captures a player's position but not his body orientation.
 
This study asks two questions: does a defender's orientation at the start of an off-ball run affect its outcome, and can this set-up be measured for individual defenders, so that they can be judged on what they control rather than on the outcome?

## Data and Methods

The data comprise 826 off-ball runs from the two A-League 2024/25 matches with SkillCorner body pose data. Runs, run types and the dangerous-run label come from SkillCorner's dynamic events. At the start of each run, the marker (the closest opponent), the cover (the marker's nearest teammate between the runner and goal) and the direction each faces, taken from the shoulders and hips, are derived from the pose data.

Each run is classified into one of three states: the runner is in front of the marker (within 90° of his facing); behind the marker but in front of the cover (rescued); or behind both (unseen). Effects are estimated with linear regression for separation gained (metres) and logistic regression for dangerous runs (odds ratios), controlling for defender distance, speed, goal-side position, run type, pitch third, defensive phase and match. Standard errors are clustered by defender. Machine learning was not used: with two matches, the priority is interpretable effect sizes with honest uncertainty. The full analysis is in `submission.ipynb`.

## Results

Body orientation matters as a threshold rather than a gradual cost. While the runner is in front of the marker, the exact angle makes little difference, but once he gets behind the marker's shoulder he gains around half a metre of extra space.

Defending a run is a job for two players. When the marker loses the runner but the cover has him in front (25% of runs), the run is no more likely to become dangerous. When neither has him in front (15% of runs), the runner gains around a metre of extra space and the run is about 2.6 times as likely to become dangerous. The result held in all nine robustness checks. A defender further away facing the runner made no difference, so it really is the cover who matters (Fig. 1).

<p align="center">
  <img src="figs/fig_three_states.png" width="600" alt="When a run starts, who has the runner in front of him?">
</p>
<p align="center"><em>Figure 1. The three states at the start of a run.</em></p>

Outcomes remain an imperfect measure of individual defending, since a well set-up defender can still concede a dangerous run. We therefore rate each defender's set-up against what an average defender would do in the same situations, in the same spirit as expected goals. Defenders with only a few runs are kept close to the average, so a handful of moments cannot make anyone look extreme. With two matches, these ratings demonstrate the approach rather than rank players (Fig. 2).

<p align="center">
  <img src="figs/scouting_card.png" width="600" alt="Example defender rating">
</p>
<p align="center"><em>Figure 2. Example defender rating from the two matches.</em></p>

## Conclusion
 
Defensive set-up at the start of an off-ball run is both measurable and consequential. The data support the coaching principle and refine it: the relevant line is the shoulder, and responsibility is shared between the marker and the cover. A good set-up does not guarantee a good outcome, but it lowers the risk considerably, and unlike the outcome it is fully in the defender's control. This opens up a different way of judging defenders, by their habits rather than by the moments that end up in viral clips.The main limitation to this approach is the amount of data: two matches are enough to show the effect across all runs, but not yet enough to rate individual defenders reliably. With a full season of pose data, the same measures could help clubs recruit defenders whose set-up fits their system, and the ratings could be weighted towards the situations that system creates, such as a high line, where the space a runner gains from a poor set-up appeared largest in this data.


## How to Run
 
Requires Python 3.10+ and git. The notebook downloads the SkillCorner data into `data/`; no data is stored in this repository.
 
```bash
git clone https://github.com/HarshalDxt13/analytics-cup-2.0.git
cd keep-him-in-front
pip install -r requirements.txt jupyter
jupyter notebook submission.ipynb      # then Run All
```
