/**
 * FAQ data 
 *
 * The Test UI seeds a flat list of "mockQuestions" (EN + AM) and resolves each
 * question's answer at runtime by POSTing it to /api/chat/. We mirror the same
 * question set here, bucketed by category. The mobile FAQ screens use these
 * lists to populate the category dropdown and the per-question list; answers
 * are fetched via `sendChat` on tap, matching the Test UI behavior.
 *
 * Categories are split into crop-types vs livestock-types for the two tabs:
 *   Crop tab      → teff, maize, wheat, rice
 *   Livestock tab → dairy, beekeeping, fish-farming
 */
export type FaqType = {
  id: string;
  name: string;
  nameAm: string;
};

export type FaqQuestion = {
  en: string;
  am: string;
};

export const cropTypes: FaqType[] = [
  { id: "teff", name: "Teff", nameAm: "ጤፍ" },
  { id: "maize", name: "Maize", nameAm: "በቆሎ" },
  { id: "wheat", name: "Wheat", nameAm: "ስንዴ" },
  { id: "rice", name: "Rice", nameAm: "ሩዝ" },
];

export const livestockTypes: FaqType[] = [
  { id: "dairy", name: "Dairy", nameAm: "የወተት እርባታ" },
  { id: "beekeeping", name: "Beekeeping", nameAm: "የንብ ማነብ" },
  { id: "fish-farming", name: "Fish Farming", nameAm: "የዓሣ እርባታ" },
];

export const cropFAQs: Record<string, FaqQuestion[]> = {
  teff: [
    { en: "Why is adequate soil moisture important before sowing teff?", am: "ጤፍ ከመዝራቱ በፊት በቂ የአፈር እርጥበት ለምን አስፈላጊ ነው?" },
    { en: "What plowing depth is recommended for teff fields after harvest?", am: "ከተሰበሰበ በኋላ ለጤፍ ማሳዎች ምን ዓይነት የማረስ ጥልቀት ይመከራል?" },
    { en: "What is the recommended seeding rate for improved teff varieties?", am: "ለተሻሻሉ የጤፍ ዝርያዎች የሚመከረው የዘር መጠን ምን ያህል ነው?" },
    { en: "What row spacing is recommended when sowing teff in rows?", am: "ጤፍን በመስመር ሲዘራ ምን የረድፍ ክፍተት ይመከራል?" },
    { en: "Why should crop residues be incorporated into teff fields?", am: "ለምንድነው የሰብል ቅሪት ወደ ጤፍ ማሳ ውስጥ መካተት ያለበት?" },
    { en: "When should the first urea fertilizer application occur in teff?", am: "በጤፍ ውስጥ የመጀመሪያው የዩሪያ ማዳበሪያ መቼ መከሰት አለበት?" },
    { en: "What indicator shows that teff is ready for harvest?", am: "ጤፍ ለመኸር መዘጋጀቱን ምን አመላካች ነው?" },
    { en: "What moisture level is recommended for storing teff grain?", am: "የጤፍ እህል ለማከማቸት ምን ዓይነት የእርጥበት መጠን ይመከራል?" },
    { en: "Why is a \"fine, crumbly\" seedbed important for teff?", am: "ለምንድነው \"ጥሩ፣ ፍርፋሪ\" ዘር አልጋ ለጤፍ ጠቃሚ የሆነው?" },
    { en: "How should you manage waterlogging in teff fields?", am: "በጤፍ ማሳ ላይ የውሃ መጨናነቅን እንዴት መቆጣጠር አለቦት?" },
    { en: "When is the second plowing for teff typically done?", am: "ሁለተኛው ለጤፍ ማረስ በተለምዶ የሚሠራው መቼ ነው?" },
    { en: "When is the third plowing for teff typically done?", am: "ሦስተኛው ለጤፍ ማረስ በተለምዶ የሚሠራው መቼ ነው?" },
    { en: "What is the total number of plowings recommended for virgin land for teff?", am: "ለድንግል መሬት ለጤፍ የሚመከር አጠቃላይ የማረሻ ብዛት ስንት ነው?" },
    { en: "How deep should teff seeds be covered?", am: "የጤፍ ዘር ምን ያህል ጥልቀት መሸፈን አለበት?" },
    { en: "Why is it advised to plow in the autumn for teff?", am: "በመኸር ወቅት ለጤፍ ማረስ ለምን ይመከራል?" },
    { en: "What is the impact of too much fertilizer on teff?", am: "ከመጠን በላይ ማዳበሪያ በጤፍ ላይ ምን ተጽዕኖ ያሳድራል?" },
    { en: "When should weeding be completed for teff?", am: "ለጤፍ አረም ማለቅ ያለበት መቼ ነው?" },
    { en: "What is the main cause of teff lodging?", am: "የጤፍ ማረፊያ ዋና መንስኤው ምንድን ነው?" },
    { en: "What is the benefit of \"transplanting\" teff seedlings?", am: "የጤፍ ችግኞችን \"መተከል\" ምን ጥቅም አለው?" },
    { en: "What tool is recommended for mechanized teff harvesting?", am: "ለሜካናይዝድ ጤፍ ምርት ምን አይነት መሳሪያ ይመከራል?" },
    { en: "How long should harvested teff dry in the field?", am: "ጤፍ በሜዳ ላይ ምን ያህል ጊዜ ይደርቃል?" },
    { en: "What is the maximum moisture content for safe teff storage?", am: "ለጤፍ ማከማቻ ከፍተኛው የእርጥበት መጠን ምን ያህል ነው?" },
    { en: "What is the role of NPS fertilizer in teff production?", am: "NPS ማዳበሪያ በጤፍ ምርት ውስጥ ያለው ሚና ምን ይመስላል?" },
    { en: "Why is crop rotation important for teff?", am: "ለምንድነው ሰብል ማሽከርከር ለጤፍ ጠቃሚ የሆነው?" },
    { en: "What is the maximum moisture for storing grains mixed with teff?", am: "ከጤፍ ጋር የተቀላቀለ እህል ለማከማቸት ከፍተኛው እርጥበት ምን ያህል ነው?" },
  ],
  maize: [
    { en: "What is the maturity period for lowland maize varieties?", am: "ለቆላማ የበቆሎ ዝርያዎች የብስለት ጊዜ ስንት ነው?" },
    { en: "What is the maturity period for mid-highland (Weyna Dega) maize varieties?", am: "ለመካከለኛው ደጋ (ወይና ደጋ) የበቆሎ ዝርያዎች የብስለት ጊዜ ስንት ነው?" },
    { en: "What is the maturity period for highland (Dega) maize varieties?", am: "ለደጋ (ደጋ) የበቆሎ ዝርያዎች የብስለት ጊዜ ስንት ነው?" },
    { en: "What is the ideal soil condition (tilth) for a maize seedbed?", am: "ለበቆሎ ዘር መሬት ተስማሚ የአፈር ሁኔታ (እርሻ) ምንድነው?" },
    { en: "How should erosion be managed on sloped land for maize?", am: "ለበቆሎ በተዳረሰ መሬት ላይ የአፈር መሸርሸርን እንዴት ማከም ይቻላል?" },
    { en: "How many times should continuously cultivated land be plowed for maize?", am: "ያለማቋረጥ የሚታረስ መሬት ለበቆሎ ስንት ጊዜ መታረስ አለበት?" },
    { en: "How many times should virgin or fallow land be plowed for maize?", am: "ለበቆሎ ምን ያህል ጊዜ ድንግል ወይም የደረቀ መሬት መታረስ አለበት?" },
    { en: "What is the recommended row spacing for maize?", am: "ለበቆሎ የሚመከር የረድፍ ክፍተት ምንድን ነው?" },
    { en: "What is the recommended spacing between maize plants?", am: "በበቆሎ ተክሎች መካከል የሚመከር ክፍተት ምንድን ነው?" },
    { en: "How many maize seeds should be planted per hole?", am: "በአንድ ጉድጓድ ውስጥ ስንት የበቆሎ ዘር መትከል አለበት?" },
    { en: "At what depth should maize seeds be planted?", am: "የበቆሎ ዘሮች በየትኛው ጥልቀት መትከል አለባቸው?" },
    { en: "What is the recommended seeding rate for maize per hectare?", am: "የበቆሎ ዘር በሄክታር ምን ያህል ይመከራል?" },
    { en: "When is the best time to apply NPS fertilizer to maize?", am: "NPS ማዳበሪያን በቆሎ ላይ ለመተግበር የተሻለው ጊዜ መቼ ነው?" },
    { en: "When should the first split of urea be applied to maize?", am: "የመጀመሪያው የዩሪያ ክፍፍል በቆሎ ላይ መቼ መተግበር አለበት?" },
    { en: "When should the second split of urea be applied to maize?", am: "ሁለተኛው የዩሪያ ክፍፍል በቆሎ ላይ መተግበር ያለበት መቼ ነው?" },
    { en: "Why is weed control critical during the first 4 weeks of maize growth?", am: "በመጀመሪያዎቹ 4 ሳምንታት የበቆሎ እድገት ውስጥ የአረም መከላከል ወሳኝ የሆነው ለምንድነው?" },
    { en: "How many times should maize be weeded?", am: "በቆሎ ስንት ጊዜ አረም ማረም አለበት?" },
    { en: "What moisture content is ideal for shelling maize?", am: "በቆሎ ለመቅዳት ምን ዓይነት የእርጥበት መጠን ተስማሚ ነው?" },
    { en: "Which maize varieties are recommended for the mid-highlands?", am: "ለመካከለኛው ደጋማ ቦታዎች የትኞቹ የበቆሎ ዝርያዎች ይመከራል?" },
    { en: "What are examples of early-maturing maize varieties?", am: "ቀደምት የበሰሉ የበቆሎ ዝርያዎች ምሳሌዎች ምንድናቸው?" },
    { en: "What is the benefit of using \"QPM\" maize varieties?", am: "\"QPM\" የበቆሎ ዝርያዎችን መጠቀም ምን ጥቅም አለው?" },
    { en: "At what growth stage is maize most sensitive to drought?", am: "በቆሎ ለድርቅ በጣም ተጋላጭ የሆነው በየትኛው የእድገት ደረጃ ላይ ነው?" },
    { en: "What are the signs of nitrogen deficiency in maize?", am: "በቆሎ ውስጥ የናይትሮጅን እጥረት ምልክቶች ምንድ ናቸው?" },
    { en: "How should you store maize to maintain food safety?", am: "የምግብ ደህንነትን ለመጠበቅ በቆሎ እንዴት ማከማቸት አለብዎት?" },
    { en: "What is the recommended urea rate for maize in most regions?", am: "በአብዛኛዎቹ ክልሎች ለበቆሎ የሚመከር የዩሪያ መጠን ምን ያህል ነው?" },
    { en: "What is \"top dressing\" in the context of maize?", am: "በበቆሎ አውድ ውስጥ \"ከፍተኛ አለባበስ\" ምንድን ነው?" },
    { en: "Why is rotation with legumes recommended for maize fields?", am: "ለበቆሎ እርሻዎች በጥራጥሬዎች መዞር ለምን ይመከራል?" },
    { en: "How should you identify Fall Armyworm infestation in maize?", am: "የ Fall Armyworm በበቆሎ ላይ መከሰቱን እንዴት መለየት አለብዎት?" },
    { en: "What is the first sign of phosphorus deficiency in maize?", am: "በቆሎ ውስጥ የፎስፈረስ እጥረት የመጀመሪያው ምልክት ምንድነው?" },
    { en: "Why must maize cobs be dehusked before drying?", am: "ለምንድነው የበቆሎ ኮኖች ከመድረቁ በፊት ከቆሻሻ ማፅዳት ያለባቸው?" },
    { en: "What is a \"crunch test\" for maize?", am: "ለበቆሎ \"የክራንች ሙከራ\" ምንድን ነው?" },
    { en: "Why is row planting better than broadcasting for maize?", am: "ለምንድነው በመስመር መዝራት ለበቆሎ ከማሰራጨት የተሻለ የሆነው?" },
    { en: "What is the ideal pH range for maize cultivation?", am: "ለበቆሎ ልማት ተስማሚ የሆነ የፒኤች ክልል ምን ያህል ነው?" },
    { en: "What is the main benefit of using improved maize seeds?", am: "የተሻሻሉ የበቆሎ ዘሮችን መጠቀም ዋናው ጥቅም ምንድን ነው?" },
    { en: "How should you store maize to prevent weevil damage?", am: "የእምቦጭ ጉዳትን ለመከላከል በቆሎ እንዴት ማከማቸት አለብዎት?" },
    { en: "What is the purpose of thinning maize seedlings?", am: "የበቆሎ ችግኞችን የማቅጠም ዓላማ ምንድን ነው?" },
    { en: "When is the ideal time to harvest maize for silage?", am: "በቆሎ ለማጨድ ተስማሚ ጊዜ መቼ ነው?" },
  ],
  wheat: [
    { en: "What is the optimal sowing date for wheat in the highlands?", am: "በደጋማ አካባቢዎች ለስንዴ የሚዘራበት ምርጥ ቀን ምንድነው?" },
    { en: "Which wheat varieties are resistant to stem rust?", am: "ከግንድ ዝገት የሚቋቋሙት የትኞቹ የስንዴ ዓይነቶች ናቸው?" },
    { en: "What is the recommended fertilizer rate for irrigated wheat?", am: "ለመስኖ ስንዴ የሚመከረው የማዳበሪያ መጠን ምን ያህል ነው?" },
    { en: "When is the best time to apply herbicides in wheat fields?", am: "በስንዴ ማሳዎች ውስጥ ፀረ-አረም መድኃኒቶችን ለመተግበር የተሻለው ጊዜ መቼ ነው?" },
    { en: "At what moisture level should wheat be harvested to prevent shattering?", am: "ስንዴ መሰባበርን ለመከላከል በየትኛው የእርጥበት ደረጃ ላይ መሰብሰብ አለበት?" },
    { en: "How does crop rotation with faba beans benefit wheat yields?", am: "በፋባ ባቄላ የሰብል ማሽከርከር የስንዴ ምርትን እንዴት ይጠቅማል?" },
    { en: "What are the symptoms of yellow rust in wheat?", am: "በስንዴ ውስጥ ቢጫ ዝገት ምልክቶች ምንድ ናቸው?" },
    { en: "What is the ideal seeding rate for broadcasted wheat?", am: "ለስርጭት ስንዴ በጣም ጥሩው የዘር መጠን ምን ያህል ነው?" },
  ],
  rice: [
    { en: "Which rice varieties are best for upland rainfed conditions?", am: "ለደጋ ዝናብ ተስማሚ የሆኑት የትኞቹ የሩዝ ዓይነቶች ናቸው?" },
    { en: "What is the recommended water level during the vegetative stage of paddy rice?", am: "በፓዲ ሩዝ የእፅዋት ደረጃ ወቅት የሚመከር የውሃ መጠን ምን ያህል ነው?" },
    { en: "How do you manage weeds in flooded rice fields?", am: "በጎርፍ በተጥለቀለቁ የሩዝ ማሳዎች ላይ አረሞችን እንዴት ይቆጣጠራሉ?" },
    { en: "What is the ideal spacing for transplanting rice seedlings?", am: "የሩዝ ችግኞችን ለመትከል ተስማሚው ክፍተት ምንድን ነው?" },
    { en: "When should the first top-dressing of nitrogen be applied to rice?", am: "የመጀመሪያው የናይትሮጅን ልብስ መልበስ በሩዝ ላይ መቼ መተግበር አለበት?" },
    { en: "What are the control measures for rice blast disease?", am: "የሩዝ ፍንዳታ በሽታን ለመቆጣጠር ምን እርምጃዎች ናቸው?" },
    { en: "At what percentage of golden grains should rice be harvested?", am: "በምን ያህል መቶኛ የወርቅ እህል ሩዝ መሰብሰብ አለበት?" },
    { en: "Why is land leveling critical for irrigated rice cultivation?", am: "ለመስኖ ሩዝ ልማት የመሬት መስተካከል ወሳኝ የሆነው ለምንድነው?" },
  ],
};

export const livestockFAQs: Record<string, FaqQuestion[]> = {
  dairy: [
    { en: "What are the five preconditions to verify before starting a dairy farm?", am: "የወተት እርባታ ከመጀመሩ በፊት ለማረጋገጥ አምስት ቅድመ-ሁኔታዎች ምንድን ናቸው?" },
    { en: "Which dairy breeds are best suited for highland (Dega) areas?", am: "ለደጋ (ደጋ) አካባቢዎች የትኞቹ የወተት ዝርያዎች ተስማሚ ናቸው?" },
    { en: "Can indigenous cattle breeds thrive in lowland (Kolla) areas?", am: "በቆላማ (ቆላ) አካባቢዎች አገር በቀል የከብት ዝርያዎች ሊበቅሉ ይችላሉ?" },
    { en: "What equipment is essential for milking operations?", am: "ለወተት ስራዎች ምን ዓይነት መሳሪያዎች አስፈላጊ ናቸው?" },
    { en: "Why should a dairy farm site be slightly sloped?", am: "ለምንድነው የወተት እርባታ ቦታ በትንሹ ተዳፋት የሆነው?" },
    { en: "What is the role of infrastructure in dairy farming?", am: "በወተት እርባታ ላይ የመሰረተ ልማት ሚና ምን ይመስላል?" },
    { en: "Why is colostrum critical for newborn calves?", am: "ኮሎስትረም ለአዲስ ለተወለዱ ጥጃዎች ወሳኝ የሆነው ለምንድነው?" },
    { en: "Within what timeframe should a calf receive its first colostrum?", am: "ጥጃ የመጀመሪያውን ኮሎስትረም መቀበል ያለበት በየትኛው የጊዜ ገደብ ውስጥ ነው?" },
    { en: "What is the recommended daily milk yield for a high-quality crossbred cow?", am: "ከፍተኛ ጥራት ላለው የተዳቀለ ላም በየቀኑ የሚመከረው የወተት ምርት ምን ያህል ነው?" },
    { en: "What is \"Mastitis\" and how does it affect dairy cows?", am: "\"Mastitis\" ምንድን ነው እና የወተት ላሞችን እንዴት ይጎዳል?" },
    { en: "Why is regular deworming important for cattle?", am: "ለምንድነው አዘውትሮ ማረም ለከብቶች ጠቃሚ የሆነው?" },
    { en: "What is the \"dry period\" for a dairy cow?", am: "ለወተት ላም \"ደረቅ ጊዜ\" ምንድን ነው?" },
    { en: "How does heat stress affect milk production?", am: "የሙቀት ጭንቀት በወተት ምርት ላይ ምን ተጽዕኖ ያሳድራል?" },
    { en: "What is the primary purpose of a \"biogas plant\" on a dairy farm?", am: "በወተት እርባታ ላይ \"የባዮጋዝ ተክል\" ዋና ዓላማ ምንድን ነው?" },
    { en: "What is the ideal age for a heifer's first breeding?", am: "ጊደር ለመጀመሪያ ጊዜ መራቢያ የሚሆን ተስማሚ ዕድሜ ስንት ነው?" },
    { en: "How can you detect if a cow is in \"heat\"?", am: "ላም በ \"ሙቀት\" ውስጥ መሆኗን እንዴት ማወቅ ይቻላል?" },
    { en: "What is \"Artificial Insemination\" (AI)?", am: "\"ሰው ሰራሽ ማዳቀል\" (AI) ምንድን ነው?" },
    { en: "Why is it important to provide clean water to dairy cows?", am: "ለወተት ላሞች ንጹህ ውሃ መስጠት ለምን አስፈለገ?" },
    { en: "What is the recommended floor type for a dairy barn?", am: "ለወተት ጎተራ የሚመከር የወለል አይነት ምንድ ነው?" },
    { en: "Why is the \"dry period\" essential for a cow?", am: "ለምንድነው \"ደረቅ ወቅት\" ለላም አስፈላጊ የሆነው?" },
    { en: "What causes \"Milk Fever\" in dairy cows?", am: "በወተት ላሞች ላይ \"የወተት ትኩሳት\" መንስኤው ምንድን ነው?" },
    { en: "How often should a dairy cow give birth to maintain profitability?", am: "አንድ የወተት ላም ትርፋማነትን ለመጠበቅ ምን ያህል ጊዜ መውለድ አለባት?" },
    { en: "What is the recommended feed for high-yielding dairy cows?", am: "ከፍተኛ ምርት ለሚሰጡ የወተት ላሞች የሚመከረው ምግብ ምንድን ነው?" },
    { en: "How often should cattle be vaccinated against LSD?", am: "ከብቶች በኤልኤስዲ ላይ ምን ያህል ጊዜ መከተብ አለባቸው?" },
    { en: "Why is record keeping important in dairy farming?", am: "በወተት እርባታ ውስጥ መዝገቡ አስፈላጊ የሆነው ለምንድነው?" },
    { en: "Why is proper ventilation important in dairy cattle housing?", am: "በወተት ከብቶች መኖሪያ ውስጥ ትክክለኛ አየር ማናፈሻ ለምን አስፈላጊ ነው?" },
    { en: "What milk yield can Holstein Friesian cows produce daily?", am: "የሆልስቴይን ፍሪስያን ላሞች በየቀኑ ምን ዓይነት ወተት ማምረት ይችላሉ?" },
    { en: "How often does a healthy cow typically come into heat?", am: "ጤናማ ላም ብዙውን ጊዜ ወደ ሙቀት የሚመጣው ስንት ጊዜ ነው?" },
    { en: "How much colostrum should a calf receive within the first two hours?", am: "በመጀመሪያዎቹ ሁለት ሰዓታት ውስጥ አንድ ጥጃ ምን ያህል ኮሎስትረም መቀበል አለበት?" },
    { en: "What disease causes inflammation of the udder?", am: "የጡት እብጠት መንስኤ ምን ዓይነት በሽታ ነው?" },
    { en: "How often should feed and water troughs be cleaned?", am: "ምን ያህል ጊዜ መመገብ እና የውሃ ማጠራቀሚያዎች ማጽዳት አለባቸው?" },
    { en: "What is the minimum depth for burying an animal carcass?", am: "የእንስሳትን አስከሬን ለመቅበር ዝቅተኛው ጥልቀት ምን ያህል ነው?" },
    { en: "How should you manage manure to prevent fly breeding?", am: "የዝንብን እርባታ ለመከላከል ፍግ እንዴት ማስተዳደር አለብዎት?" },
    { en: "What are the symptoms of \"Foot and Mouth Disease\"?", am: "\"የእግር እና የአፍ በሽታ\" ምልክቶች ምንድ ናቸው?" },
  ],
  beekeeping: [
    { en: "What type of beehive is recommended for modern beekeeping?", am: "ለዘመናዊ የንብ ማነብ ምን ዓይነት ቀፎ ይመከራል?" },
    { en: "What are the signs of a failing queen bee?", am: "የወደቀች ንግስት ንብ ምልክቶች ምንድ ናቸው?" },
    { en: "When is the best time of day to inspect a beehive?", am: "ቀፎን ለመመርመር የቀኑ ምርጥ ጊዜ መቼ ነው?" },
    { en: "What plants are considered excellent forage for honeybees?", am: "ለንብ ማር ጥሩ መኖ ተብለው የሚታሰቡት ዕፅዋት የትኞቹ ናቸው?" },
    { en: "How can you protect hives from ants and other pests?", am: "ቀፎዎችን ከጉንዳን እና ከሌሎች ተባዮች እንዴት መጠበቅ ይችላሉ?" },
    { en: "What is the proper method for extracting honey without destroying the comb?", am: "ማበጠሪያውን ሳያጠፉ ማር ለማውጣት ትክክለኛው ዘዴ ምንድነው?" },
    { en: "How often should weak colonies be fed during dry seasons?", am: "በደረቁ ወቅቶች ደካማ ቅኝ ግዛቶች ምን ያህል ጊዜ መመገብ አለባቸው?" },
    { en: "How do you prevent swarming in a strong colony?", am: "በጠንካራ ቅኝ ግዛት ውስጥ መንቀጥቀጥን እንዴት መከላከል ይቻላል?" },
  ],
  "fish-farming": [
    { en: "What is the ideal pond depth for rearing tilapia?", am: "ቲላፒያ ለማደግ ተስማሚ የሆነ የኩሬ ጥልቀት ምንድነው?" },
    { en: "How often should you feed fish in a grow-out pond?", am: "በማደግ ላይ በሚገኝ ኩሬ ውስጥ ምን ያህል ጊዜ ዓሦችን መመገብ አለብዎት?" },
    { en: "What are the signs of oxygen depletion in a pond?", am: "በኩሬ ውስጥ የኦክስጅን እጥረት ምልክቶች ምንድ ናቸው?" },
    { en: "What is the optimal water pH range for aquaculture?", am: "ለአኳካልቸር ምርጡ የውሃ ፒኤች ክልል ምን ያህል ነው?" },
    { en: "Why is fertilization important before stocking fish fingerlings?", am: "የዓሣ ጣቶችን ከማከማቸት በፊት ማዳበሪያ ለምን አስፈላጊ ነው?" },
    { en: "At what size should tilapia fingerlings be stocked into the main pond?", am: "የቲላፒያ ጣቶች በየትኛው መጠን ወደ ዋናው ኩሬ ማከማቸት አለባቸው?" },
    { en: "How can you prevent predatory birds from attacking your pond?", am: "አዳኝ ወፎች በኩሬዎ ላይ እንዳይጠቁ እንዴት መከላከል ይችላሉ?" },
    { en: "What is the recommended protein percentage for juvenile fish feed?", am: "ለወጣቶች ዓሳ መኖ የሚመከረው የፕሮቲን መቶኛ ስንት ነው?" },
  ],
};
