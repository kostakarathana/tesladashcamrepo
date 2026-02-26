Overview
-----------

This repo starts as just having a directory called tesla_camera_videos, which contains hundreds of mp4 video clips from the tesla. Most are quite short, 15s - 1 min. The project also contains the directory persons, which is explained in **goal**


Goal
-----------

Produce a new directory called persons which contains jpg/png images of EVERY person seen within the tesla videos.


Process Ideas
-----------

**cleaning** : firstly, it seems unreasonable to use every frame of every video. Create a directory called 'frames' that contains a mass dump of frames from the videos, but ONLY frames from every 0.5 second of video, so 2 frames / second.

**processing** : YoloV8 seems to be the best option to use next. In using YoloV8, we go through the frames and identify unique people. When someone is identified, add them to the persons directory.


Outcome
-----------
the persons directory being filled with all unique people seen throughout the tesla cam videos. 


