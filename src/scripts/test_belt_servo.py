#sudo chmod 666 /dev/belt_servo

# from vassar_feetech_servo_sdk import ServoController
# import time

# SERVO_ID = 10
# SPEED_VALUE = 30

# # Feetech STS3215 Register Map Details
# SPEED_REG = 46
# REG_LEN = 2     

# with ServoController(servo_ids=[SERVO_ID], servo_type="sts") as controller:
#     print("Switching servo to Wheel Mode (Constant Speed Mode)...")
#     controller.set_operating_mode(SERVO_ID, 1) 
#     time.sleep(0.1)
    
#     print(f"Streaming constant speed command: {SPEED_VALUE}")
#     try:
#         while True:
#             controller.packet_handler.write2ByteTxRx(
#                 SERVO_ID, 
#                 SPEED_REG, 
#                 SPEED_VALUE
#             )
            
#             time.sleep(0.05)
            
#     except KeyboardInterrupt:
#         print("\nStopping conveyor belt safely...")
#         controller.packet_handler.write2ByteTxRx(
#             SERVO_ID, 
#             SPEED_REG, 
#             0
#         )
#         controller.set_operating_mode(SERVO_ID, 0)
#         time.sleep(0.1)

# sudo chmod 666 /dev/belt_driver

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
import time

SERVO_ID = 10
SPEED_VALUE = 30

bus = FeetechMotorsBus(
    port="/dev/belt_driver",
    motors={"belt": Motor(SERVO_ID, "sts3215", MotorNormMode.RANGE_M100_100)},
)
bus.connect()

try:
    print("Switching servo to Wheel Mode (Constant Speed Mode)...")
    with bus.torque_disabled("belt"):  # unlocks EEPROM so the mode change sticks
        bus.write("Operating_Mode", "belt", OperatingMode.VELOCITY.value)
    time.sleep(0.1)

    print(f"Running at constant speed: {SPEED_VALUE}")
    bus.write("Goal_Velocity", "belt", SPEED_VALUE, normalize=False)

    while True:
        time.sleep(0.5)  # servo keeps its speed; nothing to resend

except KeyboardInterrupt:
    print("\nStopping conveyor belt safely...")
    bus.write("Goal_Velocity", "belt", 0, normalize=False)
    time.sleep(0.1)
    with bus.torque_disabled("belt"):
        bus.write("Operating_Mode", "belt", OperatingMode.POSITION.value)

finally:
    bus.disconnect()
