# The MIT License (MIT)
# Copyright © 2024 It's AI
import logging
import random

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.


# from detection.attacks.data_augmentation import DataAugmentator
# from detection.validator.models import ValDataRow
# from detection.validator.reward import get_rewards
# from detection.utils.uids import get_random_uids
# from detection.validator.generate_version import generate_random_version

# from detection import __version__

# import time
# from typing import List
# import torch

from segmentation_processer import SegmentationProcesser

import numpy as np

texts = ["The sun was blazing, the air smelled like sunscreen, and the beach was packed with people enjoying the warmth of summer.","winer is cold, sometimes A strong wind is blowing."]
# texts=['Anatomy Health Crafts Cars Home Finance Medicine Fashion Fitness Art Environment Travel Law Hobbies What Is the History of the State Seal of Washington? The Washington state seal depicts an ink drawing of President George Washington. View slideshow of images above Watch the Did-You-Know slideshow Follow @wiseGEEK Article Details Written By: N. Swensson Edited By: Melissa Wiley Last Modified Date: 09 December 2016 Copyright Protected: 2003-2016 Conjecture Corporation Print this Article Free Widgets for your Site/Blog Did You Know? The great magician and escape artist Harry Houdini died on Halloween in 1926. more... get widget This Day in History December 11 , 1946 : UNICEF was established. more... get widget Subscribe to wiseGEEK Learn something new every day More Info... by email wiseGEEK Slideshows These 10 facts about space will blow your mind Top 10 amazing movie makeup transformations Adorable animal families that will make you "aww" 10 hilariously insightful foreign wHuman: 10 movie makeup', 'be considering a summit with his closest allies, including British Prime Minister Tony Blair and Spanish Prime Minister Jose Maria Aznar, as early as this weekend. The meeting would allow them to finalize their diplomatic and military strategy regarding Iraq before taking any further action at the United Nations. With France threatening to veto any resolution backing war, the US had grown increasingly frustrated with the slow pace of negotiations. All three leaders and the host nation had not signed off on the summit Thursday night, and there would be no final word on the prospects for', '2015 (5) April 2015 (9) March 2015 (11) December 2014 (3) November 2014 (3) October 2014 (1) September 2014 (1) May 2014 (2) April 2014 (7) February 2014 (1) January 2014 (5) December 2013 (5) November 2013 (6) October 2013 (4) September 2013 (3) August 2013 (5) July 2013 (3) June 2013 (3) May 2013 (4) April 2013 (1) March 2013 (8) February 2013 (2) January 2013 (5) December 2012 (1) November 2012 (5) October 2012 (1) September 2012 (6) August 2012 (3) July 2012 (7) June 2012 (2) May 2012 (4) April 2012 (6) March 2012 (9) February 2012 (13) January 2012 (11) December 2011 (8) November 2011 (2) October 2011 (6) September 2011 (10) August 2011 (11) July 2011 (18) June 2011 (13) May 2011 (11) April 2011 (13) March 2011 (16) February 2011 (10) January 2011 (22) December 2010 (17) November 2010 (20) October 2010 (21) September 2010 (24) August 2010 (17) July 2010 (30) June 2010 (18) May 2010 (15) April 2010 (15) March 2010 (11) February 2010 (9) January 2010 (23) December 2009 (15) November 2009 (23) October 2009 (21) September 2009 (16) August 2009 (17) July 2009 (14) June 2009 (23) May 2009 (14) April 2009 (7) March 2009 (10) February 2009 (12) January 2009 (11) December 2008 (14) November 2008 (19) October 2008 (16) September 2008 (14) August 2008 (11) July 2008 (12) June 2008 (8) May 2008 (7) April 2008 (8) March 2008 (2) February 2008 (5) January 2008 (3) December 2007 (9) November 2007 (7) October 2007 (8) September 2007 (8) August 2007 (15) July 2007 (18) June 2007 (9) May 2007 (9) April 2007 (7) March 2007 (5) February 2007 (11) January 2007 (8) December 2006 (7) November 2006 (13) October 2006 (12) September 2006 (13) August 2006 (4) July 2006', ', in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located', "Videos - Books about Metal - Concerts / Shows - Philosophy of Metal - Metal Zines - Metal Genres - Death Metal - Black Metal - Heavy Metal - Speed Metal - Thrash - Grindcore - Metal Hall Advanced Search Welcome, Guest. Please login or register. 1 Hour | 1 Day | 1 Week | 1 Month | Forever Login with username, password and session length Home | Help | Search | Login | Register --- 100% Metal Forum (Death Metal and Black Metal) Profile of Dinaric Leather Show Posts * - This section would likely contain the user's public messages or forum posts. * - A list of threads or topics started by the user. * - Any files or media the user has attached to their posts.", "Every week, she would walk from house to house, gathering us children together for her lessons. I remember one Christmas season vividly. Deaconess Irene had been with us for about two years by then. She decided that we should put on a small play depicting the Nativity scene. I was chosen to be an angel, and I still recall the excitement and nervousness I felt as I stood behind the makeshift stage in our village church, waiting for my cue. Deaconess Irene had sewn simple costumes for us from old sheets and towels. She even made a small cradle out of wood she found nearby. The villagers were touched by her dedication and effort. On the day of the performance, the church was filled with people—a rare sight in our little village. As I stepped forward to sing my part, I saw Deaconess Irene sitting at the side, smiling warmly at us children. Her eyes shone with pride and love. That moment is etched in my memory forever. It wasn't just about learning German or Bible stories; it was about feeling loved, valued, and a sense of belonging to something greater than ourselves. Deaconess Irene Grabow left our village after several years, but her impact remained. She taught u", "Billboard 200. Billboard.com says Redeemer Of Souls logged first week sales of 33,000, which is enough to land the disc in the number six spot on the all-genre list. The band's previous best showing on the chart was with their last album, Nostradamus, which peaked at number eleven in 2008.", '{ get; set; } public GeoCoorpublic string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public G', 'sudo systemctl stop clover ``` Получите картинку с камеры утилитой `raspistill`: ```bash raspistill -o test.jpg ``` Если команда завершается с ошибкой, проверьте качество подключения шлейфа камеры к Raspberry Pi или замените его. ## Настройки камеры Ряд параметров камеры - размер изображения, максимальную частоту кадров, экспозицию - можно настроить в файле `main_camera.launch`. Список настраиваемых параметров можно [посмотреть в репозитории cv_camera](https://github.com/OTL/cv_camera#parameters). Параметры, не указанные в этом списке, можно указывать через [код параметра OpenCV](https://docs.opencv.org/3.3.1/d4/d15/group__videoio__flags__base.html). Например, для установки фиксированной экспозиции добавьте следующие параметры в ноду камеры: ```xml <param name="property_0_code" value="21"/> <!-- property code 21 is CAP_PROP_AUTO_EXPOSURE --> <param name="property_0_value" value="0.25"/> <!-- property values are normalized as per OpenCV specs', 'prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Serial Killer And I Know It’ The second track ‘I’m A Sexually Insane Maniac’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Sexually Insane Maniac’ The third track ‘I’m A Serial Killer And I Know It (Reprise)’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Serial Killer And I Know It (Reprise)’ The fourth track ‘I’m A Sexually Insane Maniac (Reprise)’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Sexually Insane Maniac (R']
# texts = ["The sun was blazing, the air smelled like sunscreen, and the beach was packed with people enjoying the warmth of summer."]
labels = [
    False,  # The
    True,   # sun (weather)
    False,  # was
    True,   # blazing (weather)
    False,  # the
    False,  # air
    False,  # smelled
    False,  # like
    True,   # sunscreen (smell)
    False,  # and
    False,  # the
    True,   # beach (location)
    False,  # was
    False,  # packed
    False,  # with
    True,   # people
    False,  # enjoying
    False,  # the
    True,   # warmth (feeling)
    False,  # of
    True,   # summer (time)
]

def test_validator_process():
    """
    Test the llm generated text detection request by sending a sample ai text.
    """
    # augmentator = DataAugmentator(device=self.config.neuron.device)
    segmentation_processer = SegmentationProcesser()
    
    text_, labels_ = segmentation_processer.subsample_words(texts[0], labels)
    words = texts[0].split()
    print(f"words: {text_} \n {labels_}")   
    
    cnt_challenges_for_check = random.randint(1, min(10, len(texts)))
    check_ids = np.random.choice(np.arange(len(texts)).astype(int), size=cnt_challenges_for_check, replace=False)
    check_ids = np.array(sorted(check_ids))
    
    flatten_check_ids = []
    flatten_check_ids += [labels] * 2
    # cur_mask = np.concatenate([len(text_labels) * [i in check_ids] for i, text_labels in enumerate(labels_)])
    # cur_ids = np.where(cur_mask)[0]
    # flatten_check_ids.append(cur_ids)
    print(f"flatten_check_ids: {flatten_check_ids}")


if __name__ == "__main__":

    test_validator_process()