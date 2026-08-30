# sudo chmod 666 /dev/ttyACM0
# sudo chmod 666 /dev/ttyACM1

from vassar_feetech_servo_sdk import ServoController
import time

SERVO_ID = 10
SPEED_VALUE = 24

# Feetech STS3215 Register Map Details
SPEED_REG = 46
REG_LEN = 2     

with ServoController(servo_ids=[SERVO_ID], servo_type="sts") as controller:
    print("Switching servo to Wheel Mode (Constant Speed Mode)...")
    controller.set_operating_mode(SERVO_ID, 1) 
    time.sleep(0.1)
    
    print(f"Streaming constant speed command: {SPEED_VALUE}")
    try:
        while True:
            controller.packet_handler.write2ByteTxRx(
                SERVO_ID, 
                SPEED_REG, 
                SPEED_VALUE
            )
            
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("\nStopping conveyor belt safely...")
        controller.packet_handler.write2ByteTxRx(
            SERVO_ID, 
            SPEED_REG, 
            0
        )
        controller.set_operating_mode(SERVO_ID, 0)
        time.sleep(0.1)
