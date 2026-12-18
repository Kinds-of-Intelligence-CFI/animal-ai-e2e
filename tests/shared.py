import os
import socket

E2E_TEST_PLATFORM = "E2E_TEST_PLATFORM"
AAI_EXE_PATH = "AAI_EXE_PATH"
from animalai.environment import AnimalAIEnvironment
import time
import numpy as np
from mlagents_envs.base_env import ActionTuple, DecisionSteps, TerminalSteps
from typing import Callable, Optional
import pickle
from PIL import Image
from screenshot_compare import compare_screenshots

# TODO: reloading the AAI environment takes up most the time - share between tests?

try:
    platform = os.environ[E2E_TEST_PLATFORM]
except KeyError:
    raise EnvironmentError(f"Environment variable '{E2E_TEST_PLATFORM}' not set")

try:
    env_path = os.environ[AAI_EXE_PATH]
except KeyError:
    raise EnvironmentError(f"Environment variable '{AAI_EXE_PATH}' not set")
print(f"Using env_path: {env_path}")

# Rays per agent in every test environment (raysPerSide = (TOTAL_RAYS - 1) / 2)
TOTAL_RAYS = 9


# The player listens on BASE_PORT + worker_id
BASE_PORT = 5005


def free_worker_id() -> int:
    """A random worker id whose port nothing else on this machine is listening on."""
    while True:
        worker_id = int(np.random.randint(1, 101))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("localhost", BASE_PORT + worker_id))
            except OSError:
                continue
        return worker_id


def get_aai_env(
    configuration_file: str,
    no_graphics: bool = True,
    use_Camera: bool = False,
    seed: int = int(time.time()),
    timescale: int = 10,
) -> tuple[str, DecisionSteps, TerminalSteps, AnimalAIEnvironment]:
    env = AnimalAIEnvironment(
        file_name=env_path,
        arenas_configurations=configuration_file,
        seed=seed,
        play=False,
        useCamera=use_Camera,
        no_graphics=no_graphics,
        useRayCasts=True,
        raysPerSide=int((TOTAL_RAYS - 1) / 2),
        rayMaxDegrees=30,
        inference=True,
        # Absolute, so the player doesn't depend on how it resolves a relative -logFile path
        log_folder=os.path.abspath("."),
        timescale=timescale,
        resolution=512,
        base_port=BASE_PORT,
        worker_id=free_worker_id(),
    )
    behavior = list(env.behavior_specs.keys())[0]  # Get the first behavior name
    env.step()  # Need to make a first step in order to get an observation.
    dec, term = env.get_steps(behavior)
    return behavior, dec, term, env


forwards_action = ActionTuple(
    continuous=np.zeros((1, 0)),
    discrete=np.array([[1, 0]], dtype=np.int32),
)

backwards_action = ActionTuple(
    continuous=np.zeros((1, 0)),
    discrete=np.array([[2, 0]], dtype=np.int32),
)

nothing_action = ActionTuple(
    continuous=np.zeros((1, 0)),
    discrete=np.array([[0, 0]], dtype=np.int32),
)


def run_behaviour_in_aai(
    configuration_file: str,
    expected_reward: float,
    secondary_behaviour: Callable[[float], ActionTuple],
    primary_behaviour: Optional[ActionTuple] = None,
    watch: bool = False,
) -> None:
    behavior, dec, term, env = (
        get_aai_env(configuration_file)
        if not watch
        else get_aai_env(
            configuration_file, no_graphics=False, use_Camera=True, timescale=1
        )
    )
    if primary_behaviour is not None:
        while len(term) == 0:
            env.set_actions(behavior, primary_behaviour)
            env.step()
            dec, term = env.get_steps(behavior)
        env.step()  # Need to make a first step in order to get an observation.
        dec, term = env.get_steps(behavior)
    done = False
    episode_Reward = 0
    while not done:
        if len(dec.reward) > 0:
            episode_Reward += dec.reward[0]

        if len(term) > 0:
            episode_Reward += term.reward[0]
            done = True
            break

        env.set_actions(behavior, secondary_behaviour(episode_Reward))
        env.step()
        dec, term = env.get_steps(behavior)
    print(f"Episode reward: {episode_Reward}")
    try:
        assert (
            abs(episode_Reward - expected_reward) < 0.2
        ), f"Unexpected episode reward, got {episode_Reward} but expected {expected_reward}"
    finally:
        env.close()


def run_screenshot_test(
    config: str,
    expected_screenshot_path: str,
    update_screenshot: bool = False,
    test_name: str = "",
):
    _, dec, _, env = get_aai_env(config, False, True, 1234)
    try:
        camera_output = env.get_obs_dict(dec.obs)["camera"]
        # Unity outputs image dimensions in a different order to those expected by Image, so transpose so we can view
        camera_output = np.transpose(camera_output, (1, 2, 0))
        if update_screenshot:
            # Warning! If we e.g. add an item to the crowded arena config we may need to update this config
            with open(expected_screenshot_path, "wb") as file:
                pickle.dump(camera_output, file)
    finally:
        env.close()
    with open(expected_screenshot_path, "rb") as file:
        # Deserialize and load the object from the file
        expected_camera_output = pickle.load(file)
    comparison = compare_screenshots(expected_camera_output, camera_output)
    if not comparison.passed:
        scale_image = lambda image: np.array(image * 255, dtype=np.uint8)
        expected_camera_output_scaled = scale_image(expected_camera_output)
        camera_output_scaled = scale_image(camera_output)
        expected_camera_output_image = Image.fromarray(expected_camera_output_scaled)
        camera_output_image = Image.fromarray(camera_output_scaled)
        # Widen before subtracting so negative differences don't wrap around
        difference_image = Image.fromarray(
            np.abs(
                expected_camera_output_scaled.astype(np.int16)
                - camera_output_scaled.astype(np.int16)
            ).astype(np.uint8)
        )
        # Bright where the local SSIM is low, i.e. where the screenshots differ structurally
        ssim_difference_image = Image.fromarray(
            scale_image(np.clip(1 - comparison.ssim_map, 0, 1))
        )

        # Create directory if it doesn't exist
        dump_dir_name = f"{platform}_{test_name}_screenshot_test_dump"
        os.makedirs(dump_dir_name, exist_ok=True)

        expected_camera_output_image.save(
            os.path.join(dump_dir_name, f"Expected_{test_name}.png")
        )
        camera_output_image.save(
            os.path.join(dump_dir_name, f"Observed_{test_name}.png")
        )
        difference_image.save(
            os.path.join(dump_dir_name, f"Difference_{test_name}.png")
        )
        ssim_difference_image.save(
            os.path.join(dump_dir_name, f"SSIMDifference_{test_name}.png")
        )
        # Save pickle file for debugging
        with open(
            os.path.join(dump_dir_name, f"{test_name}_screenshot_test.pickle"), "wb"
        ) as f:
            pickle.dump(camera_output, f)
        raise AssertionError(f"Screenshot differs from {expected_screenshot_path}: {comparison}")
