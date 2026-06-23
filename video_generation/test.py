from video_pipeline import VideoPipeline
from tts_engine import TTSConfig
from pathlib import Path

HERE = Path(__file__).resolve().parent

pipeline = VideoPipeline(
    tts_cfg=TTSConfig(
        backend='namaa_dahih_lora',
        namaa_finetuned=True,
        ref_audio_path=str(HERE / 'reference.wav'),
        ref_audio_text='تقولّه: أنا نفسي أسمع أغنية كاملة بس، كاملة، وهأبقى مبسوطة! اللطيف، يا عزيزي، عشان أطمنك عليها يعني، إن هي واحدة واحدة بدأت تتكيف مع دا، وبدأ كمان يبقى عندها قدرة على التحكم، بقت تقدر تتحكّم في هلاوسها الموسيقية،',
    )

)
pipeline.preview_slide(
    slide={
        'title': 'ما هو الـ Machine Learning؟',
        'layout': 'concept',
        'concepts': ['Supervised Learning', 'Unsupervised Learning'],
        'bullets': ['بيتعلم من البيانات', 'بيحسّن نفسه'],
        'narration': 'النهارده حنتكلم عن الـ machine learning',
    },
    idx=0

)
