
import unittest
import cv2

import pathlib

class TestFaceDetection(unittest.TestCase):
    def test_face_detection(self):
        # Path to the cascade file
        cascade_path = (
            pathlib.Path(cv2.__file__).parent.absolute()
            / "data/haarcascade_frontalface_default.xml"
        )

        # Create a classifier
        clf = cv2.CascadeClassifier(str(cascade_path))

        # Read the test image
        test_image_path = pathlib.Path(__file__).parent.absolute() / "test_face.jpg"
        img = cv2.imread(str(test_image_path))

        # Convert the image to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = clf.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Assert that at least one face is detected
        self.assertGreater(len(faces), 0, "No faces detected in the test image.")

if __name__ == '__main__':
    unittest.main()
