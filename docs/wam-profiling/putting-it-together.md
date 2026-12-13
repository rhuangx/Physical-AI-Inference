---
title: "Putting It Together"
---

# Putting It Together { .note-title }

## Foreword

The previous notes profiled six World Action Models one at a time, and this page sets them side by side on Thor to see where a call's time goes and whether it finishes before the robot runs out of actions. Only two keep up: Cosmos 3 Edge, at 1.07 s for 2.13 s of actions, and Fast-WAM's first-frame mode, at 265 ms for 0.5 s. Neither decodes any video while it acts. The others take two to twenty times longer than their actions last, and V-JEPA 2-AC, which plans by search, takes almost two thousand times longer. This page covers what each model generates before it acts, where the time goes, what that implies for WAM design, and how their reported accuracy compares with their speed.



## 1. What each model generates before it acts

A **call** is one run of the model, from camera images to new actions. The models differ most in what they generate on the way, and in how much robot motion one call covers.

Each box is one pass through a network, and each dot one action the call returns. Box widths count passes, not time: encoders and the video decode are drawn wide, video-model passes narrow and action passes thin. In Cosmos Policy, DreamZero and Cosmos 3 Edge the video model denoises the actions in the same passes as the video, so all their passes are video-model passes.

<figure markdown="span">
  ![One row per WAM, one box per pass in one call, and one dot per action it returns. Cosmos Policy: an image encode, 5 joint passes that denoise video and actions together, and a video decode, for 16 actions that last 0.8 s. DreamZero: a text encoder pass, an image encode, 2 passes that update its KV cache and 16 denoising passes, for 24 actions that last 1.6 s. LingBot-VA, a later chunk: an image encode, 2 cache passes and 21 video passes, then 51 action passes, for 16 actions that last 0.8 s. Fast-WAM, first frame: a text encoder pass, an image encode, 1 video pass over the current frame and 10 action passes, and the evaluation runs 10 of the 32 actions it returns, 0.5 s. Fast-WAM, IDM: the same with 10 video passes over the imagined future and a cache pass before the 10 action passes. V-JEPA 2-AC: an image encode, then 10 rounds of 2 predictor passes, each over 400 candidate plans, for 1 action that spans 0.25 s. Cosmos 3 Edge: an image encode and 8 passes that denoise video and actions together, with the reasoner inside the first passes, for 32 actions that last 2.13 s](../assets/wam-putting-it-together/passes.svg){ width="100%" }
</figure>

The two models that keep up run few passes for many actions. DreamZero and LingBot-VA run long trains of passes for each chunk, and V-JEPA 2-AC runs its predictor over 400 candidates for a single action.



## 2. Where the time goes on Thor

On the left, each model's call on Thor split into the parts all of them share, as a share of the call, since the calls range from a quarter of a second to eight minutes. On the right, the real-time ratio, the time a call takes divided by how long its actions last, on a log scale. Below the dashed line at 1, the next call could be ready before the robot runs out of actions.

<figure markdown="span">
  ![Two panels on the same rows, one row per WAM on Thor. Left, each call split by part as a share of the call, into text encoder, image encode, video model, action model, video decode, planning search and other. Right, the real-time ratio on a log scale from 0.1 to 10,000, with a dashed line at 1. Cosmos Policy 1,683 ms per call, of which 392.5 ms image encode, 552.9 ms video model and 725.2 ms video decode, ratio 2.10 against 0.8 s. DreamZero 21,626 ms, of which 148.8 ms text encoder, 530.9 ms image encode and 20,929 ms video model, ratio 13.5 against 1.6 s. LingBot-VA, a later chunk, 15,485 ms, of which 66.8 ms image encode, 5,132 ms video model and 10,256 ms action model, ratio 19.4 against 0.8 s. Fast-WAM first frame 264.6 ms, of which 54.2 ms text encoder, 15.8 ms image encode, 49.8 ms video model and 134.4 ms action model, ratio 0.53 against 0.5 s. Fast-WAM IDM 931.4 ms, of which 53.9, 15.9, 702.5 and 146.8 ms, ratio 1.86. V-JEPA 2-AC 486.6 s, of which 0.14 s image encode and 485.4 s planning search, ratio 1,947 against 0.25 s. Cosmos 3 Edge 1,068.8 ms, of which 32.6 ms text encoder, 50.2 ms image encode and 947.1 ms video model, ratio 0.50 against 2.13 s. Only Cosmos 3 Edge and Fast-WAM's first-frame mode are below 1](../assets/wam-putting-it-together/where-time-goes.svg){ width="100%" }
</figure>

The video model takes most of the call in every design that generates video except Cosmos Policy, whose decode takes more, and in the two that keep up it is a single pass or a few short ones. Where the actions run many denoising passes of their own, they take the largest part instead.



## 3. Architectural implications for WAM inference

1. **Don't decode video the robot never reads.** Cosmos Policy spends close to half its step decoding 33 future images that acting never uses, and Fast-WAM's decode adds 432 ms to an IDM call. The two models that keep up decode no video at all.

2. **Imagine as little of the future as acting needs.** Fast-WAM reads the current frame once in 50 ms, and imagining the future first takes its video passes to 703 ms. DreamZero and LingBot-VA generate a video chunk on every call, and their video passes alone take about thirteen and six times as long as their actions last. What imagining less costs in accuracy was not measured here.

3. **Cut repeated passes.** Every pass rereads its weights, so the pass count sets the time: 51 action passes are two thirds of LingBot-VA's chunk, and re-encoding the same instruction is a fifth of Fast-WAM's first-frame call. The accuracy cost of fewer steps was not measured here.

4. **Search multiplies everything.** V-JEPA 2-AC scores 400 candidate plans over 10 rounds for one action, 8,000 predictor sequences per call, which takes minutes on Thor.

5. **On Thor, bytes moved set the pace.** Every model here except V-JEPA 2-AC waits on memory, using more of Thor's bandwidth than of its FLOP/s, so every repeated pass and every decoded image costs the bytes it reads. V-JEPA 2-AC is the exception, held back instead by Thor's FP32 compute on its CUDA cores.



## 4. Accuracy against speed

LIBERO is the one benchmark that four of these models and the fastest VLAs all report. The chart sets each reported average over its four suites against the time per call measured on Thor. The scores are the reported ones, not measured here.

<figure markdown="span">
  ![Reported LIBERO success, averaged over its four suites, against time per call on Thor on a log scale from 50 ms to 30 s. WAMs as diamonds: Fast-WAM first frame 97.75% at 264.6 ms, Fast-WAM IDM 98.55% at 931.4 ms, Cosmos Policy 98.5% at 1,682.9 ms and LingBot-VA 98.5% at 15,485.4 ms. VLAs as circles: GR00T N1.7 97.0% at 74.3 ms, π0 94.2% at 153.3 ms, OpenVLA-OFT 97.1% at 179.6 ms and π0.5 96.85% at 180.5 ms](../assets/wam-putting-it-together/libero.svg){ width="100%" }
</figure>

The WAMs score as high as the best VLAs, but none is faster. Fast-WAM's first-frame mode comes closest, at 97.75% in 265 ms, about three and a half times GR00T N1.7's 74 ms for 97.0%. Imagining the future first, in IDM mode, adds 0.8 points for three and a half times the time. Apart from π0, every score falls between 96.85% and 98.55%, too close to rank on a benchmark this near its ceiling. LingBot-VA's report does not say which of its checkpoints the average comes from.

The models trained on DROID report other tests, each on its own tasks and robots, so they do not place the models against each other the way LIBERO does:

- **RoboLab**, a DROID simulation of 120 language tasks, lists Cosmos 3 Edge at 22.9%, DreamZero at 25.7% and π0.5 at 28.0%. It does not say which DreamZero checkpoint it ran.
- **DreamZero** reaches 22.5% success and 49% task progress on unseen tasks on a real DROID robot.
- **V-JEPA 2-AC**, zero-shot in two labs it never saw and over 10 trials per task, reaches a goal position every time, grasps a cup 65% and a box 25% of the time, and picks and places them 80% and 65% of the time.

None of the WAMs reports a result that sets its accuracy against the time it takes. On a real robot the two meet: a call that ends after its actions run out leaves the robot waiting or acting on an older plan.
