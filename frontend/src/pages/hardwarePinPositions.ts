export type HardwarePinPosition = {
  photo: string;
  label: string;
  pinX: number;
  pinY: number;
};

export const hardwarePinPositions: Record<string, HardwarePinPosition> = {
  esp32: { photo: '/hardware/esp32.jpg', label: 'ESP32', pinX: 550, pinY: 260 },
  pir: { photo: '/hardware/pir.jpg', label: 'PIR sensor', pinX: 110, pinY: 250 },
  hcsr04: { photo: '/hardware/hcsr04.jpg', label: 'HC-SR04', pinX: 310, pinY: 250 },
  buzzer: { photo: '/hardware/buzzer.jpg', label: 'Buzzer', pinX: 775, pinY: 220 },
  led: { photo: '/hardware/led.jpg', label: 'LED', pinX: 915, pinY: 220 },
};
