Optional: labelled test pictures, so that benchmark.py can measure the real accuracy (mAP).

Put a .txt next to each picture, with the same name (photo1.jpg, photo1.txt). Or use two folders: images/ and labels/.
One object per line, the four corners of the rotated box:   x1 y1 x2 y2 x3 y3 x4 y4
With the class number in front if the model has more than one class:   class x1 y1 x2 y2 x3 y3 x4 y4
The corners may be 0-1 or in pixels.

Use other pictures than for the calibration. Without labels, benchmark.py only compares each version with FP32.
