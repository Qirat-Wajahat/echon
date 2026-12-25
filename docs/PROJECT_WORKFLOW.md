# ECHON workflow

What happens to one message, in order. For the parts and files involved, see [System architecture](SYSTEM_ARCHITECTURE.md).

## A spoken message

1. **Record.** The browser records until the user stops, stops talking (hands-free mode) or reaches 60 seconds. If the camera is on, the face is read at the same time on the device.
2. **Send.** The recording goes to `/analyze` with recent turns, the chosen language and, if there is one, the expression summary.
3. **Check.** The server checks type and size, converts the sound, and deletes its copies after the reply.
4. **Judge the recording.** Too short, silent or noisy recordings get a low reliability, and the voice reading is left out or counts less.
5. **Read the voice.** The Whisper encoder turns the sound into 1,536 numbers. A linear classifier gives a score for each of six emotions.
6. **Write down the words.**

   | Choice on screen | Model used |
   |---|---|
   | Detect | Whisper small finds the language. If it hears Urdu, the Urdu-trained Whisper writes the words. |
   | English | Groq Whisper when turned on, otherwise Whisper small |
   | Urdu | The Urdu-trained Whisper |
   | Urdu + English | Groq Whisper when turned on, otherwise Whisper small, with a hint to keep English words in English letters. A recording that is all English is written down as English |

7. **Check the language.** Hindi script, or speech that is not clearly English or Urdu, is not used. If the words were probably misheard, ECHON asks for a repeat.
8. **Read the words.** The text model scores 28 labels, clause by clause, and groups them into the six emotions. Roman Urdu words are turned into Urdu script for the model only.
9. **Combine** voice, words and face into one reading.
10. **Find the finer feeling,** first from what the person said ("I feel guilty"), then from the text model or a clearly surprised face.
11. **Compare voice and words.** If they clearly differ, and the voice reading is reliable, ECHON may ask about it once.
12. **Choose the reply:** danger or despair first, then urgent symptoms, then unclear speech, then everything else.
13. **Word the reply.** Groq writes it if allowed and its answer passes the checks. Otherwise ECHON uses its own phrases.
14. **Show and say it.** The page shows the reply, Echo reacts, and `/speak` returns ECHON's voice. If that takes over 9 seconds, the device's own voice is used.

## A typed message

The message goes to `/chat`, then follows steps 8 to 14. There is no recording, so there is no voice reading and no doubt about misheard words. If the camera is on, the expression is still combined with the words.

## Which steps apply

| Step | Spoken | Typed |
|---|---|---|
| Recording checks, voice emotion, speech to text | Yes | No |
| Expression reading | If the camera is on | If the camera is on |
| Emotion from words, finer feeling | Yes | Yes |
| Combining | Voice, words, face | Words, face |
| "Your voice sounds different" | If reliable | No |
| Planner, Groq wording, spoken reply | Yes | Yes |

## When something is missing

| What fails | What ECHON does |
|---|---|
| The recording is poor | Uses the words, or asks for a repeat |
| Groq transcription fails | Uses Whisper small on the server |
| A Groq reply is in the wrong language or unreadable | Asks the same model once more, then the next model |
| Groq's main reply model is out of quota | Uses the backup model, or its own words if the person is hurting |
| All Groq models fail | Uses its own words |
| ECHON's voice is slow or missing | Uses the device's voice |
| The infrared camera is not found | Uses the normal camera |
| The camera is refused | Continues with words and voice |

## Conversation history

The browser saves conversations on the user's device and sends up to 16 earlier turns with each message. The server does not store them. History lets ECHON follow a topic, accept corrections, notice a change of mood, and avoid repeating itself.
