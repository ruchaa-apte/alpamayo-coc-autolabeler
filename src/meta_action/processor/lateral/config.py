# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from meta_action.processor.common import OFFROAD, Threshold

# Turn rate is rad/METER; at low off-road speed it inflates from terrain heading
# jitter, so off-road cutoffs are ~30x higher (see scripts/_offroad_threshold_probe).
_STEER = 0.05 if OFFROAD else 0.001
_SHARP = 0.15 if OFFROAD else 0.05  # dataset-wide p96 (55 runs); 0.25 was too conservative

LATERAL_SEGMENTATION_THRESHOLDS = [
    Threshold("agent_velocity_along_heading", -0.1),  # Reverse
    Threshold("agent_heading_change_rate", _STEER),  # Steer Left
    Threshold("agent_heading_change_rate", -_STEER),  # Steer Right
    Threshold("agent_heading_change_rate", _SHARP),  # Sharp Left
    Threshold("agent_heading_change_rate", -_SHARP),  # Sharp Right
]


# Caption-specific minimum segment lengths (in ticks) used for cleaning/merging.
# Values can be tuned; unspecified captions default to LATERAL_MIN_LEN_TICKS.
DEFAULT_LATERAL_MIN_LEN_TICKS = 10
LATERAL_MIN_LEN_TICKS_BY_CAPTION = {
    "GoStraight": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "SteerLeft": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "SteerRight": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "SharpSteerLeft": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "SharpSteerRight": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "ReverseLeft": DEFAULT_LATERAL_MIN_LEN_TICKS,
    "ReverseRight": DEFAULT_LATERAL_MIN_LEN_TICKS,
}
