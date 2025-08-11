import bittensor as bt
import time
import asyncio
import aiohttp
from miners.deberta_classifier import DebertaClassifier
import json
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, average_precision_score
import numpy as np

# texts = ["The sun was blazing, the air smelled like sunscreen, and the beach was packed with people enjoying the warmth of summer.","winer is cold, sometimes A strong wind is blowing."]
# texts = ["winer is cold, sometimes A strong wind is blowing."]
# texts=['Anatomy Health Crafts Cars Home Finance Medicine Fashion Fitness Art Environment Travel Law Hobbies What Is the History of the State Seal of Washington? The Washington state seal depicts an ink drawing of President George Washington. View slideshow of images above Watch the Did-You-Know slideshow Follow @wiseGEEK Article Details Written By: N. Swensson Edited By: Melissa Wiley Last Modified Date: 09 December 2016 Copyright Protected: 2003-2016 Conjecture Corporation Print this Article Free Widgets for your Site/Blog Did You Know? The great magician and escape artist Harry Houdini died on Halloween in 1926. more... get widget This Day in History December 11 , 1946 : UNICEF was established. more... get widget Subscribe to wiseGEEK Learn something new every day More Info... by email wiseGEEK Slideshows These 10 facts about space will blow your mind Top 10 amazing movie makeup transformations Adorable animal families that will make you "aww" 10 hilariously insightful foreign wHuman: 10 movie makeup', 'be considering a summit with his closest allies, including British Prime Minister Tony Blair and Spanish Prime Minister Jose Maria Aznar, as early as this weekend. The meeting would allow them to finalize their diplomatic and military strategy regarding Iraq before taking any further action at the United Nations. With France threatening to veto any resolution backing war, the US had grown increasingly frustrated with the slow pace of negotiations. All three leaders and the host nation had not signed off on the summit Thursday night, and there would be no final word on the prospects for', '2015 (5) April 2015 (9) March 2015 (11) December 2014 (3) November 2014 (3) October 2014 (1) September 2014 (1) May 2014 (2) April 2014 (7) February 2014 (1) January 2014 (5) December 2013 (5) November 2013 (6) October 2013 (4) September 2013 (3) August 2013 (5) July 2013 (3) June 2013 (3) May 2013 (4) April 2013 (1) March 2013 (8) February 2013 (2) January 2013 (5) December 2012 (1) November 2012 (5) October 2012 (1) September 2012 (6) August 2012 (3) July 2012 (7) June 2012 (2) May 2012 (4) April 2012 (6) March 2012 (9) February 2012 (13) January 2012 (11) December 2011 (8) November 2011 (2) October 2011 (6) September 2011 (10) August 2011 (11) July 2011 (18) June 2011 (13) May 2011 (11) April 2011 (13) March 2011 (16) February 2011 (10) January 2011 (22) December 2010 (17) November 2010 (20) October 2010 (21) September 2010 (24) August 2010 (17) July 2010 (30) June 2010 (18) May 2010 (15) April 2010 (15) March 2010 (11) February 2010 (9) January 2010 (23) December 2009 (15) November 2009 (23) October 2009 (21) September 2009 (16) August 2009 (17) July 2009 (14) June 2009 (23) May 2009 (14) April 2009 (7) March 2009 (10) February 2009 (12) January 2009 (11) December 2008 (14) November 2008 (19) October 2008 (16) September 2008 (14) August 2008 (11) July 2008 (12) June 2008 (8) May 2008 (7) April 2008 (8) March 2008 (2) February 2008 (5) January 2008 (3) December 2007 (9) November 2007 (7) October 2007 (8) September 2007 (8) August 2007 (15) July 2007 (18) June 2007 (9) May 2007 (9) April 2007 (7) March 2007 (5) February 2007 (11) January 2007 (8) December 2006 (7) November 2006 (13) October 2006 (12) September 2006 (13) August 2006 (4) July 2006', ', in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located in the Lubusz Land, in the historic region of the Lubusz Land, in the historic region of the Lubusz Land. It is located', "Videos - Books about Metal - Concerts / Shows - Philosophy of Metal - Metal Zines - Metal Genres - Death Metal - Black Metal - Heavy Metal - Speed Metal - Thrash - Grindcore - Metal Hall Advanced Search Welcome, Guest. Please login or register. 1 Hour | 1 Day | 1 Week | 1 Month | Forever Login with username, password and session length Home | Help | Search | Login | Register --- 100% Metal Forum (Death Metal and Black Metal) Profile of Dinaric Leather Show Posts * - This section would likely contain the user's public messages or forum posts. * - A list of threads or topics started by the user. * - Any files or media the user has attached to their posts.", "Every week, she would walk from house to house, gathering us children together for her lessons. I remember one Christmas season vividly. Deaconess Irene had been with us for about two years by then. She decided that we should put on a small play depicting the Nativity scene. I was chosen to be an angel, and I still recall the excitement and nervousness I felt as I stood behind the makeshift stage in our village church, waiting for my cue. Deaconess Irene had sewn simple costumes for us from old sheets and towels. She even made a small cradle out of wood she found nearby. The villagers were touched by her dedication and effort. On the day of the performance, the church was filled with people—a rare sight in our little village. As I stepped forward to sing my part, I saw Deaconess Irene sitting at the side, smiling warmly at us children. Her eyes shone with pride and love. That moment is etched in my memory forever. It wasn't just about learning German or Bible stories; it was about feeling loved, valued, and a sense of belonging to something greater than ourselves. Deaconess Irene Grabow left our village after several years, but her impact remained. She taught u", "Billboard 200. Billboard.com says Redeemer Of Souls logged first week sales of 33,000, which is enough to land the disc in the number six spot on the all-genre list. The band's previous best showing on the chart was with their last album, Nostradamus, which peaked at number eleven in 2008.", '{ get; set; } public GeoCoorpublic string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public GeoCoor public string Name { get; set; } public string Shorttext { get; set; } public G', 'sudo systemctl stop clover ``` Получите картинку с камеры утилитой `raspistill`: ```bash raspistill -o test.jpg ``` Если команда завершается с ошибкой, проверьте качество подключения шлейфа камеры к Raspberry Pi или замените его. ## Настройки камеры Ряд параметров камеры - размер изображения, максимальную частоту кадров, экспозицию - можно настроить в файле `main_camera.launch`. Список настраиваемых параметров можно [посмотреть в репозитории cv_camera](https://github.com/OTL/cv_camera#parameters). Параметры, не указанные в этом списке, можно указывать через [код параметра OpenCV](https://docs.opencv.org/3.3.1/d4/d15/group__videoio__flags__base.html). Например, для установки фиксированной экспозиции добавьте следующие параметры в ноду камеры: ```xml <param name="property_0_code" value="21"/> <!-- property code 21 is CAP_PROP_AUTO_EXPOSURE --> <param name="property_0_value" value="0.25"/> <!-- property values are normalized as per OpenCV specs', 'prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Serial Killer And I Know It’ The second track ‘I’m A Sexually Insane Maniac’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Sexually Insane Maniac’ The third track ‘I’m A Serial Killer And I Know It (Reprise)’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Serial Killer And I Know It (Reprise)’ The fourth track ‘I’m A Sexually Insane Maniac (Reprise)’, continues the theme of a man with no conscience, who has been caught and is now in prison awaiting trial. He’s not sorry for what he did but he does feel that he should have done it better. ‘I’m A Sexually Insane Maniac (R']
# prompt = "A cat"

# for check_ids
# texts = ['Did you verify whether later requests continue to cause the slowdown?']
# texts = ["Loading... Find Lyrics: Artist: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z 0-9 Menu Home Songs TOP 100 Artists TOP 100 Albums TOP 100 Genres TOP 100 00's Music 90's Music 80's Music 70's Music 60's Music 50's Music Advertise Contact Us Zortam Online AutoTagger Zortam Loading... Download Zortam Mp3 Media Studio for Windows - Free Mp3 Organizer, ID3 Tag Editor, Download Cover Art, Auto Mp3 Tagger Download \Outkast - The Way You Move\ for FREE!!! This jam is so dope, you'll be grooving like never before. It's got that Outkast magic - unique flow and rhythm guaranteed to get your body moving in ways it hasn't moved since... well ever! And don't even talk about those lyrics; they're just pure fire from start till finish We never relaxinâ€™, OutKast is everlastinâ€™ Not clashinâ€™, not at all But see my nigga went to do a little actinâ€™ Now thatâ€™s for anyone askinâ€™ Give me one, pass emâ€™ Drip, drip, drop... There goes an eargasm Now you cuminâ€™ out the side of your face We tappinâ€™ right into your memory banks (Thanks) So c"]
# for random versions
# for all responses
# texts = [
#     'Did you verify whether later requests continue to cause the slowdown?',
#     'Chia seeds provide a great supply of fiber, omega-3 fats, protein, and antioxidants.',
#     'Here I create a subquery to retrieve B and append the object to the list.'
# ]

# texts = ["Loading... Find Lyrics: Artist: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z 0-9 Menu Home Songs TOP 100 Artists TOP 100 Albums TOP 100 Genres TOP 100 00's Music 90's Music 80's Music 70's Music 60's Music 50's Music Advertise Contact Us Zortam Online AutoTagger Zortam Loading... Download Zortam Mp3 Media Studio for Windows - Free Mp3 Organizer, ID3 Tag Editor, Download Cover Art, Auto Mp3 Tagger Download \Outkast - The Way You Move\ for FREE!!! This jam is so dope, you'll be grooving like never before. It's got that Outkast magic - unique flow and rhythm guaranteed to get your body moving in ways it hasn't moved since... well ever! And don't even talk about those lyrics; they're just pure fire from start till finish We never relaxinâ€™, OutKast is everlastinâ€™ Not clashinâ€™, not at all But see my nigga went to do a little actinâ€™ Now thatâ€™s for anyone askinâ€™ Give me one, pass emâ€™ Drip, drip, drop... There goes an eargasm Now you cuminâ€™ out the side of your face We tappinâ€™ right into your memory banks (Thanks) So c"]

async def test_detection_request(texts : []):
    """
    Test the llm generated text detection request by sending a sample ai text.
    """
    gen_url = "http://127.0.0.1:8099/detect_ai_from_text/"  # Adjust the URL as needed
    client_timeout = aiohttp.ClientTimeout(total=60)  # Safer default timeout

    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        try:
            bt.logging.debug(f"Sending request to {gen_url}")
            async with session.post(gen_url, json={"texts": texts}) as response:
                if response.status == 200:
                    result = await response.json()
                    # print("✅ Success:", result)
                    return result
                else:
                    bt.logging.error(f"❌ Generation failed. Status code: {response.status}")
        except Exception as e:
            bt.logging.error(f"🚨 Exception during request: {e}")

def reward(y_pred: np.array, y_true: np.array):
    """
    Reward the miner response to the dummy request. This method returns a reward
    value for the miner, which is used to update the miner's score.

    Returns:
    - float: The reward value for the miner.
    """
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        preds = np.round(y_pred)
    
        # print("-"*100)
        # print(len(y_true))
        # print(y_true)
        # print("-"*100)
        # print(len(preds))
        # print(preds)

        # accuracy = accuracy_score(y_true, preds)        
        cm = confusion_matrix(y_true, preds)
        print("-"*100)
        print(cm)
        tn, fp, fn, tp = cm.ravel()
        print("-"*100)
        print(f"tn = {tn}")
        print(f"fp = {fp}")
        print(f"fn = {fn}")
        print(f"tp = {tp}")
        print("-"*100)
        f1 = f1_score(y_true, preds)
        ap_score = average_precision_score(y_true, y_pred)

        res = {'fp_score': 1 - fp / len(y_pred),
            'f1_score': f1,
            'ap_score': ap_score}

        reward_val = sum([v for v in res.values()]) / len(res)
        return f1, res
    except Exception as e:
        bt.logging.error(f"🚨 Exception during reward calculation: {e}")
        return 0.0, {}    
            
async def test_reward():
    
    # test_pred = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # test_true = [False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False]
    test_pred = [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    test_true = [True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True]
    reward_val, res = reward(test_pred, test_true)
    print(reward_val)
    print(res)
    
    # list_data = []
    # TEST_FILE = "./detection/models/fine-tuning/transformers/examples/pytorch/token-classification/dataset/160.json"
    # with open(TEST_FILE, "r", encoding="utf-8") as f:
    #     list_data = json.load(f)

    # len_data = len(list_data)
    # for n in range(len_data):
    #     data = list_data[n]
    #     text = data["text"]
    #     tokens = data["tokens"]
    #     labels = data["labels"]
    #     labels_true = data["labels_true"]
        
    #     # print(f"Lengh Checking: {len(tokens)} {len(labels_true)} {len(labels)}")
        
    #     texts = []
    #     texts.append(text)
    #     pred = await test_detection_request(texts)
    #     reward_val, res = reward(pred[0], labels_true)
    #     print(f"Reward result = {tokens[0]} : {res}")
        
    #     try:
    #         if reward_val == 0:
    #             print(f"Bad pred==== {pred[0]}")
    #     except Exception as e:
    #         bt.logging.error(f"🚨 Exception during f1_score calculation: {e}")
    #         return 0.0, {}    

if __name__ == "__main__":
    probs = asyncio.run(test_reward())
    # print(f"probs=============={probs}")
    
    # probs = [probA[0] for probA in probs]
    # preds = [[pred] * len(text.split()) for pred, text in zip(probs, texts)]
    # bt.logging.info(f"Made predictions in {int(time.time() - start_time)}s")

    # print(f"Hiccup preds -- {probs}")
    # synapse.predictions = preds
    # print(f"Hiccup synapse: {synapse}")
    
    # origin_model = DebertaClassifier(foundation_model_path="models/deberta-v3-large-hf-weights",
    #                                        model_path="models/deberta-large-ls03-ctx1024.pth",
    #                                        device="cpu")

    # predsA = origin_model.predict_batch(texts)
    # print(f"✅ Success A Preds: {probs}")
