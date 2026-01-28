import random
import time
import math
import cv2
import mediapipe as mp


FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [2, 6, 10, 14, 18]

def _distance(point_a, point_b):
    return ((point_a.x - point_b.x) ** 2 + (point_a.y - point_b.y) ** 2) ** 0.5


def get_finger_states(hand_landmarks, handedness_label):
    """Return list of booleans [thumb, index, middle, ring, pinky]."""
    landmarks = hand_landmarks.landmark
    wrist = landmarks[0]

    thumb_tip = landmarks[FINGER_TIPS[0]]
    thumb_ip = landmarks[FINGER_PIPS[0]]
    thumb_mcp = landmarks[1]

    if handedness_label == "Right":
        thumb_aligned = thumb_tip.x < thumb_ip.x < thumb_mcp.x
    else:
        thumb_aligned = thumb_tip.x > thumb_ip.x > thumb_mcp.x

    thumb_distance = _distance(thumb_tip, wrist)
    thumb_base_distance = _distance(thumb_mcp, wrist)
    thumb_extended = thumb_aligned and thumb_distance > thumb_base_distance * 1.1

    states = [thumb_extended]
    for tip_idx, pip_idx, mcp_idx in zip(
        FINGER_TIPS[1:], FINGER_PIPS[1:], [5, 9, 13, 17]
    ):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        mcp = landmarks[mcp_idx]

        vertical_extended = tip.y < pip.y < mcp.y
        distance_extended = _distance(tip, wrist) > _distance(mcp, wrist) * 1.1
        states.append(vertical_extended and distance_extended)

    return states


def classify_rps(finger_states):
    """Classify rock/paper/scissors based on extended fingers."""
    thumb, index, middle, ring, pinky = finger_states
    extended_count = sum(finger_states)

    if extended_count >= 4:
        return "paper"
    if extended_count <= 1:
        return "rock"
    if index and middle and not ring and not pinky:
        return "scissors"

    return "unknown"

def decide_winner(player, computer):
    if player == computer:
        return "It's a tie!"
    if (player == "rock" and computer == "scissors") or (
        player == "scissors" and computer == "paper"
    ) or (player == "paper" and computer == "rock"):
        return "You win!"
    return "You lose!"


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No Camera Found")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    computer_choice = random.choice(["rock", "paper", "scissors"])
    last_update = time.time()
    round_duration = 3
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            player_move = "No hand detected"
            if results.multi_hand_landmarks and results.multi_handedness:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = results.multi_handedness[0].classification[0].label
                finger_states = get_finger_states(hand_landmarks, handedness)
                player_move = classify_rps(finger_states)
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

            elapsed = time.time() - last_update
            if elapsed >= round_duration:
                computer_choice = random.choice(["rock", "paper", "scissors"])
                last_update = time.time()
                elapsed = 0

            countdown_value = max(1, math.ceil(round_duration - elapsed))

            if player_move in {"rock", "paper", "scissors"}:
                result_text = decide_winner(player_move, computer_choice)
            else:
                result_text = "Show rock, paper, or scissors!"

            cv2.putText(
                frame,
                f"Tu: {player_move}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Computer: {computer_choice}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 0, 0),
                2,
            )
            cv2.putText(
                frame,
                result_text,
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Next move in: {countdown_value}",
                (10, 135),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Rock Paper Scissors", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
