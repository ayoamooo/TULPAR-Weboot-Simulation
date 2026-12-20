# Design references for the interactive classroom

These sources informed the engineering decisions below. The classroom controller, route planner, dialogue policy and tests were written for TULPAR. No external implementation code or pretrained weights from these research projects were copied into this change. These references do not imply equivalent experimental results.

| Source | Idea used in TULPAR | Scope |
| --- | --- | --- |
| [SayCan, Ahn et al.](https://say-can.github.io/) | Limit proposed plans to known robot skills and test whether an action can run. | TULPAR uses software checks and a map planner. It has no learned affordance model. |
| [Inner Monologue, Huang et al.](https://innermonologue.github.io/) | Return observations and execution state to the language layer. | The next request receives the current view, pose-relative distances and most recent destination. A controller monitors task progress. |
| [HOV-SG](https://hovsg.github.io/) | Separate language names from spatial object locations. | A single-room registry uses known Webots nodes. There is no learned 3D scene graph or open-vocabulary mapping. |
| [Robots That Ask For Help](https://robot-help.github.io/) | Ask a short follow-up when a request leaves the intended target uncertain. | Row and side clarification and confirmation use explicit rules. No statistical confidence guarantee is claimed. |
| [Nav2 replanning behaviour](https://docs.nav2.org/rolling/getting_started/nav2_behavior_trees/trees/nav_to_pose_with_consistent_replanning_and_if_path_becomes_invalid/) | Revisit the route as the environment changes and bound recovery attempts. | An independent Python A* planner runs inside Webots. There is no ROS dependency. |
| [Reachy Mini Conversation App](https://github.com/pollen-robotics/reachy_mini_conversation_app) | Isolate conversation and expressive robot skills from low-level actuation. | TULPAR uses its own Webots tracks, head and arm controls. |
| [llama.cpp constrained generation](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) | Constrain generated responses to a schema. | A second validator rejects unknown skills and checks motion authority even when JSON parses. |
| [Webots R2025a Lidar](https://github.com/cyberbotics/webots/blob/R2025a/docs/reference/lidar.md) | Use simulated range images to detect extra objects in the aisle. | A single horizontal scan supplements mapped furniture and forward sonar. |

See [Aktobe](aktobe.md) for the university photograph reference and the room's estimated dimensions.
